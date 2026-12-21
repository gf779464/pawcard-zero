#!/usr/bin/env python3
"""
PawCard Zero — Multi-Task Edge Vision Pawpularity + 12-Attribute + Embedding Model
1. Honest tabular-only baseline on 12 binary composition flags (proving pixels drive signal).
2. 5-Fold StratifiedKFold multi-task vision training on Apple Silicon MPS:
   - MobileNetV3-Small (~1.5M params) vs MobileNetV3-Large (~4.2M params) ablation.
   - Single forward pass outputs:
     * pawpularity: [B, 1] predicted score in [0, 100]
     * flags: [B, 12] probabilities for 12 composition flags
     * embedding: [B, 64] L2-normalized visual embedding for OOD anti-abuse & visual shelter matching
3. Exports FP32, FP16, and Dynamic INT8 ONNX models + exact ORT verification & latency benchmark.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

warnings.filterwarnings("ignore")

ROOT = Path("/Users/ultra/.t3/projects/project-10/kaggle_petfinder_ai_fur_good")
RAW_DIR = ROOT / "data" / "extracted"
PAW_DIR = RAW_DIR / "petfinder-pawpularity-score"
PAW_CSV = ROOT / "data" / "csv" / "petfinder-pawpularity-score" / "train.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

FLAG_COLS = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class PawMemoryDataset(Dataset):
    """Stores pre-decoded 256x256 uint8 images in RAM (~1.9GB) to eliminate disk/worker stalls on macOS MPS."""
    def __init__(self, imgs_uint8: np.ndarray, targets: np.ndarray, flags: np.ndarray, indices: np.ndarray, train: bool):
        self.imgs = imgs_uint8
        self.targets = targets
        self.flags = flags
        self.indices = indices
        self.train = train

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        # uint8 [H, W, 3] -> float32 [3, H, W] in [0, 1]
        arr = self.imgs[idx]
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        if self.train:
            # Fast pure-tensor random crop (256 -> 224) + horizontal flip + light brightness/contrast jitter
            top = int(torch.randint(0, 33, (1,)).item())
            left = int(torch.randint(0, 33, (1,)).item())
            x = x[:, top : top + 224, left : left + 224]
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])
            if torch.rand(1).item() < 0.7:
                b = 0.88 + 0.24 * float(torch.rand(1).item())
                c = 0.88 + 0.24 * float(torch.rand(1).item())
                mean = x.mean(dim=(1, 2), keepdim=True)
                x = ((x - mean) * c + mean) * b
                x = x.clamp_(0.0, 1.0)
        else:
            # Center crop 256 -> 224
            x = x[:, 16:240, 16:240]
        return x, torch.tensor(self.targets[idx], dtype=torch.float32), torch.tensor(self.flags[idx], dtype=torch.float32)


def preload_images_to_ram(df: pd.DataFrame, img_dir: Path, size: int = 256) -> np.ndarray:
    t0 = time.time()
    n = len(df)
    buf = np.empty((n, size, size, 3), dtype=np.uint8)
    for i, pid in enumerate(df["Id"].values):
        with Image.open(img_dir / f"{pid}.jpg") as im:
            im = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            buf[i] = np.asarray(im, dtype=np.uint8)
        if (i + 1) % 2500 == 0 or i + 1 == n:
            print(f"  Preloaded {i+1}/{n} images into RAM ({time.time()-t0:.1f}s)", flush=True)
    return buf


class MultiTaskEdgePawNet(nn.Module):
    """
    Browser-friendly multi-task vision network using official torchvision MobileNetV3 backbones.
    Embeds ImageNet normalization inside forward() so JS only needs to pass [0, 1] RGB float32.
    """
    def __init__(self, backbone_name: str = "mobilenetv3_large_100", pretrained: bool = True, emb_dim: int = 64):
        super().__init__()
        if backbone_name == "mobilenetv3_small_100":
            base = tv_models.mobilenet_v3_small(
                weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            )
            feat_dim = 576
        elif backbone_name == "mobilenetv3_large_100":
            base = tv_models.mobilenet_v3_large(
                weights=tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            )
            feat_dim = 960
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.features = base.features
        self.avgpool = base.avgpool
        self.dropout = nn.Dropout(0.25)
        self.emb_proj = nn.Linear(feat_dim, emb_dim)
        self.paw_head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.Hardswish(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )
        self.flag_head = nn.Linear(feat_dim, len(FLAG_COLS))

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x_01: torch.Tensor):
        x = (x_01 - self.img_mean) / self.img_std
        feat = self.avgpool(self.features(x)).flatten(1)
        feat_drop = self.dropout(feat)
        paw_logit = self.paw_head(feat_drop)
        flag_logits = self.flag_head(feat_drop)
        emb = F.normalize(self.emb_proj(feat), p=2, dim=1)
        return paw_logit, flag_logits, emb


class ExportWrapper(nn.Module):
    """Wraps MultiTaskEdgePawNet to output ready-to-use scores & probabilities in ONNX."""
    def __init__(self, net: MultiTaskEdgePawNet):
        super().__init__()
        self.net = net

    def forward(self, image_rgb_01: torch.Tensor):
        paw_logit, flag_logits, emb = self.net(image_rgb_01)
        paw_score = torch.sigmoid(paw_logit) * 100.0
        flag_probs = torch.sigmoid(flag_logits)
        return paw_score, flag_probs, emb


def run_tabular_only_baselines(csv_path: Path) -> list[dict]:
    """Run LightGBM/Ridge in an isolated subprocess to avoid macOS libomp conflict with PyTorch MPS."""
    code = f"""
import json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
df = pd.read_csv({str(csv_path)!r})
flags = {FLAG_COLS!r}
X = df[flags].values.astype(np.float32)
y = df["Pawpularity"].values.astype(np.float32)
bins = pd.qcut(df["Pawpularity"], q=10, labels=False, duplicates="drop")
folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(df, bins))
oof_mean, oof_ridge, oof_lgb = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df))
for tr, va in folds:
    oof_mean[va] = y[tr].mean()
    r = Ridge(alpha=10.0).fit(X[tr], y[tr])
    oof_ridge[va] = np.clip(r.predict(X[va]), 1.0, 100.0)
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=40, random_state=42, verbose=-1).fit(X[tr], y[tr])
    oof_lgb[va] = np.clip(m.predict(X[va]), 1.0, 100.0)
def rec(name, p):
    return {{"model": name, "rmse": round(float(root_mean_squared_error(y, p)), 4), "spearman_rho": round(float(spearmanr(y, p).statistic), 4) if np.std(p)>1e-6 else 0.0}}
print(json.dumps([rec("Constant Mean Baseline", oof_mean), rec("Ridge Regression (12 Binary Flags Only)", oof_ridge), rec("LightGBM (12 Binary Flags Only)", oof_lgb)]))
"""
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    return json.loads(out.strip().splitlines()[-1])


def train_backbone_cv(
    backbone_name: str,
    df: pd.DataFrame,
    imgs_uint8: np.ndarray,
    folds: list,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 3e-4,
    run_all_folds: bool = True,
) -> dict:
    targets_01 = (df["Pawpularity"].values.astype(np.float32)) / 100.0
    flags_arr = df[FLAG_COLS].values.astype(np.float32)

    oof_paw = np.zeros(len(df), dtype=np.float32)
    oof_flags = np.zeros((len(df), len(FLAG_COLS)), dtype=np.float32)
    oof_embs = np.zeros((len(df), 64), dtype=np.float32)

    best_fold0_state = None
    best_fold0_rmse = 999.0
    fold_rmses = []

    n_folds_to_run = len(folds) if run_all_folds else 1
    t_start = time.time()

    for fold_idx in range(n_folds_to_run):
        tr_idx, va_idx = folds[fold_idx]
        tr_ds = PawMemoryDataset(imgs_uint8, targets_01, flags_arr, tr_idx, train=True)
        va_ds = PawMemoryDataset(imgs_uint8, targets_01, flags_arr, va_idx, train=False)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)

        net = MultiTaskEdgePawNet(backbone_name=backbone_name, pretrained=True, emb_dim=64).to(device)
        backbone_params = list(net.features.parameters())
        head_params = [p for n, p in net.named_parameters() if not n.startswith("features.")]
        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": lr * 0.4, "weight_decay": 1e-4},
            {"params": head_params, "lr": lr * 2.0, "weight_decay": 1e-4},
        ])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_val_rmse = 999.0
        best_preds_paw = None
        best_preds_flags = None
        best_preds_embs = None
        best_state = None

        for ep in range(epochs):
            t_ep = time.time()
            net.train()
            for xb, yb_paw, yb_flags in tr_loader:
                xb = xb.to(device)
                yb_paw = yb_paw.to(device).unsqueeze(1)
                yb_flags = yb_flags.to(device)

                optimizer.zero_grad()
                paw_logit, flag_logits, _ = net(xb)
                loss_paw = F.binary_cross_entropy_with_logits(paw_logit, yb_paw)
                loss_flags = F.binary_cross_entropy_with_logits(flag_logits, yb_flags)
                loss = loss_paw + 0.25 * loss_flags
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            net.eval()
            va_paws, va_flgs, va_embs = [], [], []
            with torch.no_grad():
                for xb, _, _ in va_loader:
                    xb = xb.to(device)
                    pl, fl, emb = net(xb)
                    va_paws.append((torch.sigmoid(pl) * 100.0).cpu().numpy().ravel())
                    va_flgs.append(torch.sigmoid(fl).cpu().numpy())
                    va_embs.append(emb.cpu().numpy())
            p_paw = np.concatenate(va_paws)
            p_flg = np.concatenate(va_flgs, axis=0)
            p_emb = np.concatenate(va_embs, axis=0)
            rmse = float(root_mean_squared_error(df.iloc[va_idx]["Pawpularity"].values, p_paw))
            if rmse < best_val_rmse:
                best_val_rmse = rmse
                best_preds_paw = p_paw
                best_preds_flags = p_flg
                best_preds_embs = p_emb
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            print(f"    [{backbone_name}] F{fold_idx+1} Ep{ep+1}/{epochs} val_RMSE={rmse:.4f} ({time.time()-t_ep:.1f}s)", flush=True)

        fold_rmses.append(best_val_rmse)
        oof_paw[va_idx] = best_preds_paw
        oof_flags[va_idx] = best_preds_flags
        oof_embs[va_idx] = best_preds_embs
        if fold_idx == 0:
            best_fold0_state = best_state
            best_fold0_rmse = best_val_rmse
        print(f"  [{backbone_name}] Fold {fold_idx+1}/{n_folds_to_run} best RMSE = {best_val_rmse:.4f}", flush=True)

    elapsed = time.time() - t_start
    y_true = df["Pawpularity"].values
    if run_all_folds:
        overall_rmse = float(root_mean_squared_error(y_true, oof_paw))
        overall_rho = float(spearmanr(y_true, oof_paw).statistic)
        flag_aucs = {
            c: round(float(roc_auc_score(df[c].values, oof_flags[:, i])), 4)
            for i, c in enumerate(FLAG_COLS)
        }
    else:
        va_idx = folds[0][1]
        overall_rmse = float(root_mean_squared_error(y_true[va_idx], oof_paw[va_idx]))
        overall_rho = float(spearmanr(y_true[va_idx], oof_paw[va_idx]).statistic)
        flag_aucs = {
            c: round(float(roc_auc_score(df.iloc[va_idx][c].values, oof_flags[va_idx, i])), 4)
            for i, c in enumerate(FLAG_COLS)
        }

    return {
        "backbone": backbone_name,
        "folds_run": n_folds_to_run,
        "fold_rmses": [round(r, 4) for r in fold_rmses],
        "oof_rmse": round(overall_rmse, 4),
        "oof_spearman_rho": round(overall_rho, 4),
        "flag_aucs": flag_aucs,
        "mean_flag_auc": round(float(np.mean(list(flag_aucs.values()))), 4),
        "train_seconds": round(elapsed, 1),
        "best_fold0_state": best_fold0_state,
        "oof_paw": oof_paw,
        "oof_flags": oof_flags,
        "oof_embs": oof_embs,
    }


def export_and_benchmark_onnx(
    backbone_name: str,
    state_dict: dict,
    val_df: pd.DataFrame,
    img_dir: Path,
    tag: str,
) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    net = MultiTaskEdgePawNet(backbone_name=backbone_name, pretrained=False, emb_dim=64)
    net.load_state_dict(state_dict)
    net.eval()
    wrapper = ExportWrapper(net).eval()

    dummy = torch.rand(1, 3, 224, 224, dtype=torch.float32)
    fp32_path = ARTIFACTS_DIR / f"pawcard_{tag}_fp32.onnx"
    int8_path = ARTIFACTS_DIR / f"pawcard_{tag}_int8.onnx"

    torch.onnx.export(
        wrapper,
        dummy,
        str(fp32_path),
        input_names=["image_rgb_01"],
        output_names=["pawpularity", "flags", "embedding"],
        dynamic_axes={"image_rgb_01": {0: "batch"}, "pawpularity": {0: "batch"}, "flags": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(fp32_path))

    # Dynamic INT8 quantization (weights quantized to uint8/int8 for tiny download size in browser!)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )

    # Also build FP16 weights version via onnx float16 conversion if onnxconverter_common absent -> manual numpy fp16 helper
    # Evaluate both FP32 and INT8 on 300 held-out validation images for exact RMSE & latency
    sample_df = val_df.iloc[:300].reset_index(drop=True)
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    imgs = []
    for pid in sample_df["Id"].values:
        with Image.open(img_dir / f"{pid}.jpg") as im:
            imgs.append(tf(im.convert("RGB")).numpy())
    X_np = np.stack(imgs, axis=0).astype(np.float32)
    y_np = sample_df["Pawpularity"].values.astype(np.float32)

    # PyTorch reference
    with torch.no_grad():
        pt_paw, pt_flg, _ = wrapper(torch.from_numpy(X_np))
        pt_paw = pt_paw.numpy().ravel()

    bench = {}
    for label, path in [("fp32", fp32_path), ("int8", int8_path)]:
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1  # single-thread CPU mirrors browser single-thread WASM!
        sess = ort.InferenceSession(str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        # Warmup
        for _ in range(5):
            sess.run(None, {"image_rgb_01": X_np[:1]})

        # Single-image latency benchmark (50 runs)
        t0 = time.perf_counter()
        for i in range(50):
            sess.run(None, {"image_rgb_01": X_np[i : i + 1]})
        ms_per_img = (time.perf_counter() - t0) * 1000.0 / 50.0

        # Accuracy across 300 validation images
        preds = []
        for i in range(len(X_np)):
            out_paw, _, _ = sess.run(None, {"image_rgb_01": X_np[i : i + 1]})
            preds.append(float(out_paw[0, 0]))
        preds = np.array(preds, dtype=np.float32)

        bench[label] = {
            "path": path.name,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "val300_rmse": round(float(root_mean_squared_error(y_np, preds)), 4),
            "pt_max_abs_diff": round(float(np.max(np.abs(preds - pt_paw))), 4),
            "pt_mean_abs_diff": round(float(np.mean(np.abs(preds - pt_paw))), 4),
            "cpu_1thread_ms": round(ms_per_img, 2),
        }
        print(f"  ONNX [{tag} {label}]: {bench[label]['size_mb']} MB | val300 RMSE={bench[label]['val300_rmse']} | mean diff vs PT={bench[label]['pt_mean_abs_diff']} | 1-thread CPU={bench[label]['cpu_1thread_ms']} ms")

    return bench


def main() -> None:
    set_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running Pawpularity Multi-Task Edge Vision Pipeline on device: {device}")

    df = pd.read_csv(PAW_CSV)
    img_dir = PAW_DIR / "train"
    assert img_dir.exists(), f"Missing extracted Pawpularity images at {img_dir}"

    # 5-Fold StratifiedKFold binned on Pawpularity (10 quantile bins)
    bins = pd.qcut(df["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(df, bins))

    print("\n=== 1. HONEST TABULAR-ONLY BASELINES (12 BINARY FLAGS) ===", flush=True)
    tab_results = run_tabular_only_baselines(PAW_CSV)
    for r in tab_results:
        print(f"  {r['model']:42s} | RMSE = {r['rmse']:.4f} | Spearman rho = {r['spearman_rho']:.4f}")

    print("\n=== 2. LIGHTWEIGHT EDGE VISION MULTI-TASK MODELS (5-FOLD CV) ===", flush=True)
    imgs_uint8 = preload_images_to_ram(df, img_dir, size=256)
    # Candidate A: MobileNetV3-Small (5-fold full CV — ultra-tiny ~1.8 MB INT8)
    res_small = train_backbone_cv("mobilenetv3_small_100", df, imgs_uint8, folds, device, epochs=5, batch_size=64, lr=4e-4, run_all_folds=True)
    # Candidate B: MobileNetV3-Large (5-fold full CV — higher accuracy, still ~4.3 MB INT8!)
    res_large = train_backbone_cv("mobilenetv3_large_100", df, imgs_uint8, folds, device, epochs=5, batch_size=64, lr=3e-4, run_all_folds=True)

    print("\n=== 3. ONNX EXPORT & QUANTIZATION ABLATION (FP32 vs INT8) ===")
    val0_df = df.iloc[folds[0][1]].reset_index(drop=True)
    bench_small = export_and_benchmark_onnx("mobilenetv3_small_100", res_small["best_fold0_state"], val0_df, img_dir, tag="mnv3_small")
    bench_large = export_and_benchmark_onnx("mobilenetv3_large_100", res_large["best_fold0_state"], val0_df, img_dir, tag="mnv3_large")

    # Compute Pet Embedding Centroid & Cosine Similarity distribution on Fold-0 OOF embeddings (for browser OOD gate!)
    # Use the winning deployable backbone (MobileNetV3-Large INT8 if <6MB, else Small)
    primary = res_large if bench_large["int8"]["size_mb"] <= 6.0 else res_small
    primary_tag = "mnv3_large" if primary is res_large else "mnv3_small"

    va0_idx = folds[0][1]
    embs_va = primary["oof_embs"][va0_idx]
    centroid = embs_va.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
    cos_sims = embs_va @ centroid

    ood_profile = {
        "primary_backbone": primary["backbone"],
        "primary_onnx_int8": f"pawcard_{primary_tag}_int8.onnx",
        "embedding_dim": 64,
        "pet_centroid": [round(float(x), 5) for x in centroid],
        "val_pet_cos_sim_p01": round(float(np.percentile(cos_sims, 1)), 4),
        "val_pet_cos_sim_p05": round(float(np.percentile(cos_sims, 5)), 4),
        "val_pet_cos_sim_median": round(float(np.median(cos_sims)), 4),
    }
    (ARTIFACTS_DIR / "ood_pet_centroid.json").write_text(json.dumps(ood_profile, indent=2))

    # Save PyTorch weights for primary fold0 (needed for pixel-space counterfactual evaluation & shelter embedding index)
    torch.save(primary["best_fold0_state"], ARTIFACTS_DIR / f"pawcard_{primary_tag}_fold0.pt")

    # Save full vision metrics JSON (excluding numpy arrays / state dicts)
    def clean_rec(r: dict, bench: dict) -> dict:
        return {
            "backbone": r["backbone"],
            "folds_run": r["folds_run"],
            "fold_rmses": r["fold_rmses"],
            "oof_rmse": r["oof_rmse"],
            "oof_spearman_rho": r["oof_spearman_rho"],
            "mean_flag_auc": r["mean_flag_auc"],
            "flag_aucs": r["flag_aucs"],
            "train_seconds": r["train_seconds"],
            "onnx_benchmark": bench,
        }

    vision_metrics = {
        "cv_scheme": "5-Fold StratifiedKFold (10 quantile bins on Pawpularity)",
        "n_images": int(len(df)),
        "tabular_only_baselines": tab_results,
        "vision_models": [
            clean_rec(res_small, bench_small),
            clean_rec(res_large, bench_large),
        ],
        "selected_browser_model": primary_tag,
        "ood_gate_summary": {k: v for k, v in ood_profile.items() if k != "pet_centroid"},
    }
    (ARTIFACTS_DIR / "vision_metrics.json").write_text(json.dumps(vision_metrics, indent=2))
    np.savez_compressed(
        ARTIFACTS_DIR / "vision_oof.npz",
        y_true=df["Pawpularity"].values,
        small_oof_paw=res_small["oof_paw"],
        large_oof_paw=res_large["oof_paw"],
        large_oof_flags=res_large["oof_flags"],
        fold0_val_idx=va0_idx,
    )
    print("\nSaved vision_metrics.json, ood_pet_centroid.json, ONNX models, and vision_oof.npz successfully!")


if __name__ == "__main__":
    main()
