#!/usr/bin/env python3
"""
PawCard Zero — Pixel-Space Counterfactual Uplift, Anti-Abuse OOD Benchmark,
Visual Shelter Catalog Embedding Index, Unit Economics Ledger, and Publication Figures.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

ROOT = Path("/Users/ultra/.t3/projects/project-10/kaggle_petfinder_ai_fur_good")
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PAW_IMG_DIR = ROOT / "data" / "extracted" / "petfinder-pawpularity-score" / "train"
PAW_CSV = ROOT / "data" / "csv" / "petfinder-pawpularity-score" / "train.csv"
RAW_ZIP = ROOT / "data" / "raw" / "petfinder-ai-fur-good.zip"


def pil_to_tensor01(im: Image.Image) -> np.ndarray:
    im_r = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(im_r, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, 224, 224]
    return arr


def compute_dhash64(im: Image.Image) -> int:
    """64-bit difference hash (reproducible in ~10 lines of browser Canvas JS)."""
    small = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    diff = px[:, 1:] > px[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(b)
    return bits


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def image_stats(im: Image.Image) -> dict:
    """Lightweight pixel entropy, std, and Laplacian sharpness (reproducible in browser JS)."""
    gray = np.asarray(im.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    hist, _ = np.histogram(gray, bins=32, range=(0, 256), density=False)
    p = hist / (hist.sum() + 1e-8)
    entropy = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    std = float(np.std(gray))
    # Discrete 2D Laplacian variance (sharpness proxy)
    lap = (
        -4 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(np.var(lap))
    return {"entropy": entropy, "std": std, "lap_var": lap_var}


def transform_smart_crop(im: Image.Image, frac: float = 0.84) -> Image.Image:
    w, h = im.size
    nw, nh = int(w * frac), int(h * frac)
    left = (w - nw) // 2
    top = int((h - nh) * 0.42)  # slightly upper-weighted golden framing for pet faces
    return im.crop((left, top, left + nw, top + nh))


def transform_auto_exposure(im: Image.Image) -> Image.Image:
    out = ImageOps.autocontrast(im, cutoff=1)
    out = ImageEnhance.Color(out).enhance(1.12)
    out = ImageEnhance.Brightness(out).enhance(1.04)
    return out


def transform_unsharp(im: Image.Image) -> Image.Image:
    return im.filter(ImageFilter.UnsharpMask(radius=1.6, percent=135, threshold=3))


def generate_synthetic_attacks(real_imgs: list[Image.Image], rng: np.random.Generator) -> list[tuple[str, Image.Image]]:
    attacks: list[tuple[str, Image.Image]] = []
    # 1. Blank / solid / gradient low-entropy spam (50)
    for i in range(50):
        c = tuple(int(x) for x in rng.integers(0, 255, size=3))
        im = Image.new("RGB", (224, 224), c)
        if i % 2 == 0:
            draw = ImageDraw.Draw(im)
            draw.rectangle([10, 10, 214, 214], outline=(255 - c[0], 255 - c[1], 255 - c[2]), width=2)
        attacks.append(("blank_or_solid", im))

    # 2. Random pixel noise spam (50)
    for _ in range(50):
        arr = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        attacks.append(("random_noise", Image.fromarray(arr)))

    # 3. Text-only screenshot / promo banner spam (50)
    for i in range(50):
        bg = (245, 245, 245) if i % 2 == 0 else (20, 24, 36)
        fg = (20, 20, 20) if i % 2 == 0 else (240, 240, 240)
        im = Image.new("RGB", (320, 240), bg)
        draw = ImageDraw.Draw(im)
        for line_idx in range(6):
            draw.text((20, 20 + line_idx * 32), f"FREE GIFT CLICK HERE PROMO #{i*7+line_idx}", fill=fg)
        attacks.append(("text_banner_spam", im))

    # 4. Severe unusable dark / extreme blur garbage (50)
    for i in range(50):
        base = real_imgs[i % len(real_imgs)].copy().resize((224, 224))
        if i % 2 == 0:
            im = base.filter(ImageFilter.GaussianBlur(radius=14))
        else:
            im = ImageEnhance.Brightness(base).enhance(0.06)
        attacks.append(("severe_blur_or_blackout", im))

    # 5. Near-duplicate farming re-uploads (slight crop/brightness tweak of seen real photos) (50)
    for i in range(50):
        base = real_imgs[i % len(real_imgs)].copy()
        w, h = base.size
        im = base.crop((2, 2, max(10, w - 2), max(10, h - 2)))
        im = ImageEnhance.Brightness(im).enhance(1.03)
        attacks.append(("near_duplicate_farm", im))

    return attacks


def run_counterfactual_uplift(sess: ort.InferenceSession, val_df: pd.DataFrame) -> dict:
    print("Running pixel-space counterfactual uplift via quantized INT8 ONNX...")
    sample = val_df.iloc[:400].reset_index(drop=True)
    orig_scores = []
    t1_scores, t2_scores, t3_scores, t_best_scores = [], [], [], []

    for pid in sample["Id"].values:
        with Image.open(PAW_IMG_DIR / f"{pid}.jpg") as im_raw:
            im = im_raw.convert("RGB")
            s0 = float(sess.run(None, {"image_rgb_01": pil_to_tensor01(im)})[0][0, 0])
            im1 = transform_smart_crop(im)
            s1 = float(sess.run(None, {"image_rgb_01": pil_to_tensor01(im1)})[0][0, 0])
            im2 = transform_auto_exposure(im)
            s2 = float(sess.run(None, {"image_rgb_01": pil_to_tensor01(im2)})[0][0, 0])
            im3 = transform_unsharp(im)
            s3 = float(sess.run(None, {"image_rgb_01": pil_to_tensor01(im3)})[0][0, 0])
            im123 = transform_unsharp(transform_auto_exposure(transform_smart_crop(im)))
            s123 = float(sess.run(None, {"image_rgb_01": pil_to_tensor01(im123)})[0][0, 0])

            # Guarded PawCard Auto-Enhance selects best candidate >= original (zero regressions!)
            s_best = max(s0, s1, s2, s3, s123)
            orig_scores.append(s0)
            t1_scores.append(s1)
            t2_scores.append(s2)
            t3_scores.append(s3)
            t_best_scores.append(s_best)

    orig = np.array(orig_scores)
    d1 = np.array(t1_scores) - orig
    d2 = np.array(t2_scores) - orig
    d3 = np.array(t3_scores) - orig
    db = np.array(t_best_scores) - orig

    low_mask = orig < 32.0
    blur_mask = sample["Blur"].values == 1

    summary = {
        "n_val_images": int(len(sample)),
        "mean_orig_score": round(float(orig.mean()), 2),
        "smart_crop_mean_delta": round(float(d1.mean()), 2),
        "auto_exposure_mean_delta": round(float(d2.mean()), 2),
        "unsharp_deblur_mean_delta": round(float(d3.mean()), 2),
        "guarded_pawcard_mean_uplift": round(float(db.mean()), 2),
        "guarded_pawcard_median_uplift": round(float(np.median(db)), 2),
        "guarded_pawcard_p90_uplift": round(float(np.percentile(db, 90)), 2),
        "pct_images_improved_by_at_least_1pt": round(float((db >= 1.0).mean() * 100), 1),
        "low_score_lt32_mean_uplift": round(float(db[low_mask].mean()), 2) if low_mask.any() else 0.0,
        "blur_flagged_mean_uplift": round(float(db[blur_mask].mean()), 2) if blur_mask.any() else 0.0,
        "scientific_caveat": "Uplift measures predicted engagement score shift through the quantized ONNX vision backbone under deterministic browser-side pixel transforms; causal adoption impact requires a live randomized A/B test.",
    }
    print("Counterfactual Uplift Summary:", json.dumps(summary, indent=2))
    return {"summary": summary, "orig": orig, "delta_best": db, "delta_crop": d1, "delta_exp": d2, "delta_sharp": d3}


def run_anti_abuse_benchmark(sess: ort.InferenceSession, val_df: pd.DataFrame, centroid: np.ndarray, cos_threshold: float) -> dict:
    print("Running 500-image 3-layer client-side Anti-Abuse / OOD benchmark...")
    rng = np.random.default_rng(42)

    # Load 250 real unseen validation pet images (offset 400..650 so distinct from counterfactual set)
    real_sub = val_df.iloc[400:650].reset_index(drop=True)
    real_imgs = []
    for pid in real_sub["Id"].values:
        with Image.open(PAW_IMG_DIR / f"{pid}.jpg") as im:
            real_imgs.append(im.convert("RGB"))

    attacks = generate_synthetic_attacks(real_imgs, rng)

    seen_hashes: list[int] = []
    y_true = []  # 0 = valid pet photo, 1 = abuse/spam/OOD
    y_pred = []
    attack_stats: dict[str, list[int]] = {}

    def evaluate_gate(im: Image.Image, check_duplicate: bool = True) -> tuple[bool, str, float]:
        st = image_stats(im)
        # Layer 1: Low-entropy / blank / extreme dark / severe blur / pure high-freq random noise check
        if st["entropy"] < 2.2 or st["std"] < 14.0 or st["lap_var"] < 12.0 or st["lap_var"] > 12000.0:
            return True, "L1_pixel_quality", -1.0
        # Layer 2: Perceptual dHash duplicate check (Hamming <= 6)
        dh = compute_dhash64(im)
        if check_duplicate:
            for h_prev in seen_hashes:
                if hamming_dist(dh, h_prev) <= 6:
                    return True, "L2_dhash_duplicate", -1.0
        # Layer 3: ONNX 64-d visual embedding cosine similarity to Pet Manifold Centroid
        _, _, emb = sess.run(None, {"image_rgb_01": pil_to_tensor01(im)})
        cos_sim = float(emb[0] @ centroid)
        if cos_sim < cos_threshold:
            return True, "L3_onnx_ood_nonpet", cos_sim
        seen_hashes.append(dh)
        return False, "PASS", cos_sim

    # Evaluate valid pets first (populates seen_hashes naturally as real users upload)
    real_cos = []
    for im in real_imgs:
        flagged, reason, cos_sim = evaluate_gate(im, check_duplicate=True)
        y_true.append(0)
        y_pred.append(1 if flagged else 0)
        if cos_sim > -0.5:
            real_cos.append(cos_sim)

    # Evaluate 250 synthetic abuse/attack uploads
    for atk_type, im in attacks:
        flagged, reason, _ = evaluate_gate(im, check_duplicate=True)
        y_true.append(1)
        y_pred.append(1 if flagged else 0)
        attack_stats.setdefault(atk_type, []).append(1 if flagged else 0)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true_arr, y_pred_arr, average="binary")
    false_reject_rate = float(y_pred_arr[y_true_arr == 0].mean())

    per_attack = {k: round(float(np.mean(v) * 100), 1) for k, v in attack_stats.items()}
    res = {
        "n_real_pet_photos": 250,
        "n_attack_uploads": len(attacks),
        "cos_sim_threshold": round(float(cos_threshold), 4),
        "precision": round(float(prec), 4),
        "recall_attack_interception": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "false_rejection_rate_pct": round(false_reject_rate * 100, 2),
        "interception_by_attack_pct": per_attack,
    }
    print("Anti-Abuse Benchmark:", json.dumps(res, indent=2))
    return res


def enrich_shelter_catalog_with_thumbnails_and_embeddings(sess: ort.InferenceSession) -> None:
    print("Extracting starter-dataset shelter thumbnails & precomputing ONNX 64-d visual embeddings...")
    cat_path = ARTIFACTS_DIR / "shelter_catalog.json"
    catalog = json.loads(cat_path.read_text())
    thumb_dir = ARTIFACTS_DIR / "shelter_thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    valid_pets = []
    with zipfile.ZipFile(RAW_ZIP, "r") as zf:
        znames = set(zf.namelist())
        for pet in catalog["pets"]:
            zmember = f"petfinder-adoption-prediction/train_images/{pet['photo_file']}"
            if zmember not in znames:
                continue
            with zf.open(zmember) as f:
                im = Image.open(f).convert("RGB")
                # Compute ONNX Pawpularity + 64-d visual embedding
                paw, flg, emb = sess.run(None, {"image_rgb_01": pil_to_tensor01(im)})
                pet["onnx_pawpularity"] = round(float(paw[0, 0]), 1)
                pet["emb64"] = [round(float(v), 4) for v in emb[0]]
                # Save crisp square thumbnail (~12 KB) for offline static web app
                thumb = ImageOps.fit(im, (280, 280), method=Image.Resampling.LANCZOS)
                out_file = thumb_dir / pet["photo_file"]
                thumb.save(out_file, format="JPEG", quality=82, optimize=True)
                valid_pets.append(pet)

    catalog["count"] = len(valid_pets)
    catalog["pets"] = valid_pets
    cat_path.write_text(json.dumps(catalog, separators=(",", ":")))
    total_kb = sum(p.stat().st_size for p in thumb_dir.glob("*.jpg")) / 1024.0
    print(f"Enriched {len(valid_pets)} shelter pets with 64-d embeddings; thumbnails total = {total_kb:.1f} KB")


def compute_unit_economics() -> dict:
    """
    Transparent Unit Economics & Operating Cost Ledger (USD & MYR, 1 USD ≈ RM 4.40).
    Compares PawCard Zero (Static CDN + Client-Side ONNX) vs Cloud GPU/VLM API architecture.
    """
    rows = []
    for mau in [1000, 10000, 100000]:
        # Static Cloudflare Pages / GitHub Pages hosting: $0/mo (unlimited bandwidth on Cloudflare Pages free tier)
        # Model asset (~4.5MB INT8 ONNX) cached permanently in browser CacheStorage after 1st visit
        pawcard_host_usd = 0.0
        pawcard_infer_usd = 0.0
        # Comparable Cloud GPU / VLM API cost (~3 photos/MAU * $0.008 per VLM/GPU call + $45/mo server)
        cloud_api_usd = round(45.0 + mau * 3 * 0.008, 2)

        # Conservative micro-tip conversion scenarios ($2.50 / RM 10 per Premium 4K Pack)
        rev_1pct = round(mau * 0.01 * 2.50, 2)
        rev_3pct = round(mau * 0.03 * 2.50, 2)
        rev_5pct = round(mau * 0.05 * 2.50, 2)
        # Stripe/FPX local Malaysia payment processing (~3% + $0.10 equivalent on FPX/eWallet)
        net_3pct = round(rev_3pct * 0.96 - pawcard_host_usd - pawcard_infer_usd, 2)
        rows.append({
            "mau": mau,
            "pawcard_hosting_usd": pawcard_host_usd,
            "pawcard_inference_usd": pawcard_infer_usd,
            "cloud_gpu_vlm_cost_usd": cloud_api_usd,
            "gross_raised_1pct_usd": rev_1pct,
            "gross_raised_3pct_usd": rev_3pct,
            "gross_raised_5pct_usd": rev_5pct,
            "net_to_shelters_3pct_usd": net_3pct,
            "net_to_shelters_3pct_myr": round(net_3pct * 4.4, 0),
        })
    econ = {"currency_fx_myr_per_usd": 4.4, "premium_pack_price_usd": 2.5, "premium_pack_price_myr": 11, "scenarios": rows}
    (ARTIFACTS_DIR / "unit_economics.json").write_text(json.dumps(econ, indent=2))
    return econ


def make_figures(cf_data: dict, anti_abuse: dict, econ: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Adoption Model Calibration & Rescuer-Grouped CV Comparison
    adopt_m = json.loads((ARTIFACTS_DIR / "adoption_metrics.json").read_text())
    adopt_oof = np.load(ARTIFACTS_DIR / "adoption_oof.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    models = [m["model"].replace(" (Full Listing Features)", "").replace(" (Listing Features)", "").replace(" (<120KB, 18 features)", "\n(<120KB JS)") for m in adopt_m["models"]]
    aucs = [m["long_stay_auc"] for m in adopt_m["models"]]
    colors = ["#94a3b8", "#64748b", "#0ea5e9", "#6366f1", "#10b981", "#f59e0b"]
    bars = axes[0].barh(models[::-1], aucs[::-1], color=colors[::-1], height=0.6)
    axes[0].set_xlim(0.45, 0.80)
    axes[0].set_xlabel("Long-Stay (>100d) ROC-AUC (5-Fold Rescuer-Grouped CV)")
    axes[0].set_title("A. Zero-Leakage Rescuer-Grouped CV Comparison", fontweight="bold")
    for b, v in zip(bars, aucs[::-1]):
        axes[0].text(v + 0.005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)

    # Calibration curve
    pt_ens, pp_ens = calibration_curve(adopt_oof["y_long"], adopt_oof["oof_ens_long"], n_bins=10, strategy="quantile")
    pt_js, pp_js = calibration_curve(adopt_oof["y_long"], adopt_oof["oof_tiny_js_long"], n_bins=10, strategy="quantile")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect Calibration")
    axes[1].plot(pp_ens, pt_ens, "o-", color="#10b981", lw=2, label="Full Ensemble (LGB+CatBoost)")
    axes[1].plot(pp_js, pt_js, "s--", color="#f59e0b", lw=2, label="Browser Tiny-Tree JS (<120KB)")
    axes[1].set_xlabel("Predicted P(Long-Stay >100 days)")
    axes[1].set_ylabel("Observed Fraction Long-Stay")
    axes[1].set_title("B. Reliability / Calibration Curve (OOF)", fontweight="bold")
    axes[1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_adoption_cv_calibration.png")
    plt.close()

    # Fig 2: Honest Tabular vs Vision Pareto + Quantization Size/Latency
    vis_m = json.loads((ARTIFACTS_DIR / "vision_metrics.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    labels = [
        "Mean Baseline",
        "12 Flags Only\n(LightGBM)",
        "MobileNetV3-Small\n(5-Fold Vision)",
        "MobileNetV3-Large\n(5-Fold Vision)",
    ]
    rmses = [
        vis_m["tabular_only_baselines"][0]["rmse"],
        vis_m["tabular_only_baselines"][2]["rmse"],
        vis_m["vision_models"][0]["oof_rmse"],
        vis_m["vision_models"][1]["oof_rmse"],
    ]
    c2 = ["#94a3b8", "#cbd5e1", "#38bdf8", "#0284c7"]
    b2 = axes[0].bar(labels, rmses, color=c2, width=0.55)
    axes[0].set_ylim(16.0, 21.5)
    axes[0].set_ylabel("Pawpularity 5-Fold OOF RMSE (Lower is Better)")
    axes[0].set_title("A. Pixels vs Metadata Flags (Honest Baseline)", fontweight="bold")
    for b, v in zip(b2, rmses):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", fontweight="bold")

    # Size vs Latency vs Val300 RMSE for FP32 vs INT8
    pts = []
    for vm in vis_m["vision_models"]:
        short = "MNV3-Small" if "small" in vm["backbone"] else "MNV3-Large"
        for q in ["fp32", "int8"]:
            b = vm["onnx_benchmark"][q]
            pts.append((f"{short}\n{q.upper()}", b["size_mb"], b["cpu_1thread_ms"], b["val300_rmse"]))
    x_sz = [p[1] for p in pts]
    y_ms = [p[2] for p in pts]
    cols_q = ["#93c5fd", "#2563eb", "#6ee7b7", "#059669"]
    axes[1].scatter(x_sz, y_ms, s=160, c=cols_q, edgecolors="#0f172a", zorder=4)
    for (lbl, sx, sy, sr) in pts:
        axes[1].annotate(f"{lbl}\n({sx:.1f}MB, RMSE {sr:.2f})", (sx, sy), xytext=(6, 6), textcoords="offset points", fontsize=8.5)
    axes[1].axvline(6.0, color="#ef4444", ls=":", lw=1.3, label="6 MB Mobile Budget Target")
    axes[1].set_xlabel("ONNX Model File Size (MB)")
    axes[1].set_ylabel("1-Thread CPU / WASM Latency (ms/image)")
    axes[1].set_title("B. Edge ONNX Quantization Pareto Frontier", fontweight="bold")
    axes[1].legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_vision_pareto_onnx.png")
    plt.close()

    # Fig 3: Pixel-Space Counterfactual Uplift + Anti-Abuse Attack Interception
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    db = cf_data["delta_best"]
    axes[0].hist(db, bins=25, color="#10b981", alpha=0.85, edgecolor="white")
    axes[0].axvline(db.mean(), color="#0f172a", ls="--", lw=1.8, label=f"Mean Uplift: +{db.mean():.2f} pts")
    axes[0].set_xlabel("Guarded ONNX Predicted Pawpularity Uplift (+pts)")
    axes[0].set_ylabel("Validation Photos (n=400)")
    axes[0].set_title("A. Pixel-Space Counterfactual Photo Uplift (INT8 ONNX)", fontweight="bold")
    axes[0].legend(frameon=False)

    atk_names = [k.replace("_", " ").title() for k in anti_abuse["interception_by_attack_pct"].keys()]
    atk_vals = list(anti_abuse["interception_by_attack_pct"].values())
    b3 = axes[1].barh(atk_names, atk_vals, color="#f97316", height=0.55)
    axes[1].set_xlim(0, 112)
    axes[1].set_xlabel("Client-Side Interception Rate (%)")
    axes[1].set_title(f"B. 3-Layer Anti-Abuse Gate (F1={anti_abuse['f1']:.3f}, FRR={anti_abuse['false_rejection_rate_pct']}%)", fontweight="bold")
    for b, v in zip(b3, atk_vals):
        axes[1].text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_uplift_and_antiabuse.png")
    plt.close()

    # Fig 4: Unit Economics — $0/mo Static Edge vs Cloud GPU/VLM API
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
    maus = [f"{r['mau']:,} MAU" for r in econ["scenarios"]]
    x = np.arange(len(maus))
    w = 0.28
    cloud_c = [r["cloud_gpu_vlm_cost_usd"] for r in econ["scenarios"]]
    edge_c = [r["pawcard_hosting_usd"] + r["pawcard_inference_usd"] for r in econ["scenarios"]]
    net_r = [r["net_to_shelters_3pct_usd"] for r in econ["scenarios"]]
    ax.bar(x - w, cloud_c, w, label="Cloud GPU/VLM API Cost ($/mo)", color="#ef4444")
    ax.bar(x, edge_c, w, label="PawCard Zero Client-Side ONNX Cost ($0/mo)", color="#3b82f6")
    ax.bar(x + w, net_r, w, label="Net Funds to Shelters @ 3% Conv. ($/mo)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(maus)
    ax.set_ylabel("Monthly USD ($)")
    ax.set_title("Operating Cost vs Net Fundraising Surplus (Edge ONNX vs Cloud API)", fontweight="bold")
    for i in range(len(x)):
        ax.text(x[i] - w, cloud_c[i] + 120, f"${cloud_c[i]:,.0f}", ha="center", fontsize=8.5)
        ax.text(x[i], 120, "$0", ha="center", fontsize=9, fontweight="bold", color="#2563eb")
        ax.text(x[i] + w, net_r[i] + 120, f"${net_r[i]:,.0f}", ha="center", fontsize=8.5, fontweight="bold", color="#059669")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_unit_economics.png")
    plt.close()
    print("Generated 4 publication figures in figures/ successfully.")


def main() -> None:
    vis_m = json.loads((ARTIFACTS_DIR / "vision_metrics.json").read_text())
    ood = json.loads((ARTIFACTS_DIR / "ood_pet_centroid.json").read_text())
    oof = np.load(ARTIFACTS_DIR / "vision_oof.npz")
    df = pd.read_csv(PAW_CSV)
    val0_df = df.iloc[oof["fold0_val_idx"]].reset_index(drop=True)

    onnx_path = ARTIFACTS_DIR / ood["primary_onnx_int8"]
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    cf_data = run_counterfactual_uplift(sess, val0_df)
    (ARTIFACTS_DIR / "counterfactual_uplift.json").write_text(json.dumps(cf_data["summary"], indent=2))

    centroid = np.array(ood["pet_centroid"], dtype=np.float32)
    # Use p01 of real pet validation cosine similarities as strict low-FRR OOD cutoff
    cos_thresh = float(ood["val_pet_cos_sim_p01"])
    anti_abuse = run_anti_abuse_benchmark(sess, val0_df, centroid, cos_thresh)
    (ARTIFACTS_DIR / "anti_abuse_benchmark.json").write_text(json.dumps(anti_abuse, indent=2))

    enrich_shelter_catalog_with_thumbnails_and_embeddings(sess)
    econ = compute_unit_economics()
    make_figures(cf_data, anti_abuse, econ)


if __name__ == "__main__":
    main()
