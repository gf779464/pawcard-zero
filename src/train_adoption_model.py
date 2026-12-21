#!/usr/bin/env python3
"""
PawCard Zero — Adoption Long-Stay Risk, Calibration & Browser-Deployable Tree Export
Strictly uses RescuerID-grouped StratifiedGroupKFold (zero rescuer overlap, matching test split).
"""
from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    cohen_kappa_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path("/Users/ultra/.t3/projects/project-10/kaggle_petfinder_ai_fur_good")
CSV_DIR = ROOT / "data" / "csv" / "petfinder-adoption-prediction"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Expected stay days for official PetFinder AdoptionSpeed classes 0..4
# 0: same day, 1: 1-7d, 2: 8-30d, 3: 31-90d, 4: >100d (conservative 120d baseline)
EXPECTED_DAYS_BY_CLASS = np.array([0.5, 4.0, 19.0, 60.0, 120.0], dtype=np.float64)
RM_PER_DAY_BASE = 5.0  # Malaysian shelter food+litter baseline (sensitivity: RM 3-8/day)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi if i < n_bins - 1 else y_prob <= hi)
        if mask.sum() > 0:
            acc = y_true[mask].mean()
            conf = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def optimize_qwk_thresholds(y_true: np.ndarray, y_cont: np.ndarray) -> tuple[np.ndarray, float]:
    def loss(thresholds: np.ndarray) -> float:
        t = np.sort(thresholds)
        preds = np.digitize(y_cont, t)
        return -cohen_kappa_score(y_true, preds, weights="quadratic")

    init = np.array([0.5, 1.5, 2.5, 3.5])
    res = minimize(loss, init, method="Nelder-Mead", options={"maxiter": 500})
    best_t = np.sort(res.x)
    best_qwk = -loss(best_t)
    return best_t, float(best_qwk)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly listing-time features (zero RescuerID leakage, zero future info).
    All features are lightweight and reproducible in browser JS for shelter intake form.
    """
    out = pd.DataFrame(index=df.index)
    out["Type"] = df["Type"].astype(int)  # 1=Dog, 2=Cat
    out["Age"] = df["Age"].clip(lower=0, upper=240).astype(float)
    out["LogAge"] = np.log1p(out["Age"])
    out["IsBaby"] = (out["Age"] <= 3).astype(int)
    out["IsSenior"] = (out["Age"] >= 48).astype(int)

    out["Breed1"] = df["Breed1"].astype(int)
    out["Breed2"] = df["Breed2"].astype(int)
    out["IsMixedBreed"] = ((df["Breed2"] != 0) | (df["Breed1"].isin([307, 266, 265, 264]))).astype(int)

    out["Gender"] = df["Gender"].astype(int)
    out["Color1"] = df["Color1"].astype(int)
    out["Color2"] = df["Color2"].astype(int)
    out["Color3"] = df["Color3"].astype(int)
    out["NumColors"] = (
        (df["Color1"] != 0).astype(int)
        + (df["Color2"] != 0).astype(int)
        + (df["Color3"] != 0).astype(int)
    )
    out["IsBlackPrimary"] = (df["Color1"] == 1).astype(int)

    out["MaturitySize"] = df["MaturitySize"].astype(int)
    out["FurLength"] = df["FurLength"].astype(int)
    out["Vaccinated"] = df["Vaccinated"].astype(int)  # 1=Yes, 2=No, 3=Not Sure
    out["Dewormed"] = df["Dewormed"].astype(int)
    out["Sterilized"] = df["Sterilized"].astype(int)
    out["Health"] = df["Health"].astype(int)
    out["MedicalReadyScore"] = (
        (df["Vaccinated"] == 1).astype(int)
        + (df["Dewormed"] == 1).astype(int)
        + (df["Sterilized"] == 1).astype(int)
    )
    out["MedicalUnknownCount"] = (
        (df["Vaccinated"] == 3).astype(int)
        + (df["Dewormed"] == 3).astype(int)
        + (df["Sterilized"] == 3).astype(int)
    )

    out["Quantity"] = df["Quantity"].clip(lower=1, upper=20).astype(float)
    out["IsGroupListing"] = (df["Quantity"] > 1).astype(int)
    out["Fee"] = df["Fee"].clip(lower=0, upper=3000).astype(float)
    out["HasFee"] = (out["Fee"] > 0).astype(int)
    out["LogFee"] = np.log1p(out["Fee"])
    out["State"] = df["State"].astype(int)
    out["PhotoAmt"] = df["PhotoAmt"].clip(lower=0, upper=30).astype(float)
    out["HasPhoto"] = (out["PhotoAmt"] > 0).astype(int)
    out["LogPhotoAmt"] = np.log1p(out["PhotoAmt"])
    out["VideoAmt"] = df["VideoAmt"].clip(lower=0, upper=10).astype(float)

    # Name features
    names = df["Name"].fillna("").astype(str).str.strip()
    out["HasName"] = ((names != "") & (~names.str.lower().isin(["no name", "noname", "unnamed", "puppy", "kitten", "cat", "dog"]))).astype(int)
    out["NameLen"] = names.str.len().clip(upper=40).astype(float)

    # Description features (lightweight regex, identical logic implementable in JS)
    desc = df["Description"].fillna("").astype(str)
    out["DescCharLen"] = desc.str.len().clip(upper=3000).astype(float)
    out["LogDescLen"] = np.log1p(out["DescCharLen"])
    out["DescWordCount"] = desc.str.split().str.len().clip(upper=500).astype(float)
    out["DescExclamCount"] = desc.str.count("!").clip(upper=20).astype(float)
    out["DescHasUrgent"] = desc.str.contains(r"\b(urgent|help|save|rescue|abandon|stray|injured|sick)\b", case=False, regex=True).astype(int)
    out["DescHasFriendly"] = desc.str.contains(r"\b(friendly|playful|sweet|loving|gentle|cute|active|smart|trained)\b", case=False, regex=True).astype(int)
    out["DescHasMedical"] = desc.str.contains(r"\b(vaccin|neuter|spay|deworm|vet|healthy|steriliz)\b", case=False, regex=True).astype(int)
    out["DescHasContact"] = desc.str.contains(r"(\b01[0-9]|whatsapp|call|sms|pm|contact|facebook)", case=False, regex=True).astype(int)

    return out


# Subset of 18 clean browser-form features for the <120KB client-side Tiny-Tree model
BROWSER_FEATURES = [
    "Type",
    "Age",
    "IsMixedBreed",
    "Gender",
    "IsBlackPrimary",
    "MaturitySize",
    "FurLength",
    "Vaccinated",
    "Dewormed",
    "Sterilized",
    "Health",
    "MedicalReadyScore",
    "Quantity",
    "Fee",
    "State",
    "PhotoAmt",
    "HasName",
    "DescWordCount",
]


def export_lgb_tree_to_compact_dict(tree_node: dict) -> dict:
    """Recursively minify LightGBM tree JSON for ultra-fast client-side JS inference."""
    if "leaf_value" in tree_node:
        return {"v": round(float(tree_node["leaf_value"]), 5)}
    return {
        "f": int(tree_node["split_feature"]),
        "t": round(float(tree_node["threshold"]), 4),
        "l": export_lgb_tree_to_compact_dict(tree_node["left_child"]),
        "r": export_lgb_tree_to_compact_dict(tree_node["right_child"]),
    }


def eval_compact_tree(node: dict, x_row: np.ndarray) -> float:
    while "v" not in node:
        if x_row[node["f"]] <= node["t"]:
            node = node["l"]
        else:
            node = node["r"]
    return node["v"]


def eval_compact_model(model_json: dict, X: np.ndarray) -> np.ndarray:
    trees = model_json["trees"]
    raw = np.zeros(len(X), dtype=np.float64)
    for i in range(len(X)):
        s = 0.0
        row = X[i]
        for tr in trees:
            s += eval_compact_tree(tr, row)
        raw[i] = s
    # Logistic sigmoid for binary LightGBM
    return 1.0 / (1.0 + np.exp(-raw))


def main() -> None:
    print("Loading PetFinder Adoption Prediction dataset...")
    df = pd.read_csv(CSV_DIR / "train" / "train.csv")
    breeds = pd.read_csv(CSV_DIR / "breed_labels.csv").set_index("BreedID")["BreedName"].to_dict()
    states = pd.read_csv(CSV_DIR / "state_labels.csv").set_index("StateID")["StateName"].to_dict()

    X_full = build_features(df)
    y_multi = df["AdoptionSpeed"].values.astype(int)
    y_long = (y_multi == 4).astype(int)  # High long-stay risk (>100 days unadopted)
    groups = df["RescuerID"].values

    cat_cols = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "State"]
    num_cols = [c for c in X_full.columns if c not in cat_cols]

    sgkf = StratifiedGroupKFold(n_splits=5)
    folds = list(sgkf.split(X_full, y_multi, groups))

    # Verify strict zero-leakage RescuerID separation across all 5 folds
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        overlap = set(groups[tr_idx]).intersection(set(groups[va_idx]))
        assert len(overlap) == 0, f"Leakage in fold {fold_idx}!"
    print("Verified: 0 RescuerID overlap across all 5 StratifiedGroupKFold splits.")

    # OOF predictions storage
    oof_prior_multi = np.zeros((len(df), 5))
    oof_lr_multi = np.zeros((len(df), 5))
    oof_lgb_multi = np.zeros((len(df), 5))
    oof_cat_multi = np.zeros((len(df), 5))

    oof_lr_long = np.zeros(len(df))
    oof_lgb_long = np.zeros(len(df))
    oof_cat_long = np.zeros(len(df))
    oof_tiny_js_long = np.zeros(len(df))

    X_browser = X_full[BROWSER_FEATURES].copy()

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        X_tr, X_va = X_full.iloc[tr_idx], X_full.iloc[va_idx]
        y_tr, y_va = y_multi[tr_idx], y_multi[va_idx]
        yl_tr, yl_va = y_long[tr_idx], y_long[va_idx]

        # 0. Empirical Prior baseline
        priors = np.bincount(y_tr, minlength=5) / len(y_tr)
        oof_prior_multi[va_idx] = priors

        # 1. Regularized Logistic Regression baseline
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat_cols),
        ])
        lr_m = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500, C=0.5))])
        lr_m.fit(X_tr, y_tr)
        oof_lr_multi[va_idx] = lr_m.predict_proba(X_va)
        oof_lr_long[va_idx] = oof_lr_multi[va_idx, 4]

        # 2. Full LightGBM Multiclass + Binary Long-Stay
        lgb_m = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=5,
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.75,
            subsample=0.8,
            min_child_samples=30,
            random_state=42 + fold_idx,
            verbose=-1,
        )
        lgb_m.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_multi[va_idx] = lgb_m.predict_proba(X_va)

        lgb_b = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            colsample_bytree=0.75,
            subsample=0.8,
            min_child_samples=30,
            random_state=42 + fold_idx,
            verbose=-1,
        )
        lgb_b.fit(
            X_tr, yl_tr,
            eval_set=[(X_va, yl_va)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb_long[va_idx] = lgb_b.predict_proba(X_va)[:, 1]

        # 3. CatBoost Multiclass + Binary Long-Stay
        cat_m = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=700,
            learning_rate=0.04,
            depth=6,
            random_seed=42 + fold_idx,
            verbose=0,
        )
        cat_m.fit(X_tr, y_tr, cat_features=cat_cols, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        oof_cat_multi[va_idx] = cat_m.predict_proba(X_va)

        cat_b = CatBoostClassifier(
            loss_function="Logloss",
            iterations=700,
            learning_rate=0.04,
            depth=6,
            random_seed=42 + fold_idx,
            verbose=0,
        )
        cat_b.fit(X_tr, yl_tr, cat_features=cat_cols, eval_set=(X_va, yl_va), early_stopping_rounds=50, verbose=False)
        oof_cat_long[va_idx] = cat_b.predict_proba(X_va)[:, 1]

        # 4. Ultra-lightweight Browser-Deployable Tiny-Tree LightGBM (<120KB pure JSON, numeric splits only)
        tiny_b = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=75,
            learning_rate=0.06,
            max_depth=4,
            num_leaves=12,
            min_child_samples=40,
            colsample_bytree=0.8,
            subsample=0.85,
            random_state=42 + fold_idx,
            verbose=-1,
        )
        tiny_b.fit(
            X_browser.iloc[tr_idx], yl_tr,
            eval_set=[(X_browser.iloc[va_idx], yl_va)],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        oof_tiny_js_long[va_idx] = tiny_b.predict_proba(X_browser.iloc[va_idx])[:, 1]
        print(f"Fold {fold_idx+1}/5 done | LGB LongStay AUC={roc_auc_score(yl_va, oof_lgb_long[va_idx]):.4f} | Cat AUC={roc_auc_score(yl_va, oof_cat_long[va_idx]):.4f} | TinyJS AUC={roc_auc_score(yl_va, oof_tiny_js_long[va_idx]):.4f}")

    # Blended Ensemble (50/50 LGB + CatBoost)
    oof_ens_multi = 0.5 * oof_lgb_multi + 0.5 * oof_cat_multi
    oof_ens_long = 0.5 * oof_lgb_long + 0.5 * oof_cat_long

    def summarize(name: str, p_multi: np.ndarray | None, p_long: np.ndarray) -> dict:
        rec = {
            "model": name,
            "long_stay_auc": round(float(roc_auc_score(y_long, p_long)), 4),
            "long_stay_logloss": round(float(log_loss(y_long, p_long)), 4),
            "long_stay_brier": round(float(brier_score_loss(y_long, p_long)), 4),
            "long_stay_ece": round(float(compute_ece(y_long, p_long, n_bins=10)), 4),
        }
        if p_multi is not None:
            exp_cls = (p_multi * np.arange(5)).sum(axis=1)
            _, qwk = optimize_qwk_thresholds(y_multi, exp_cls)
            rec["multiclass_logloss"] = round(float(log_loss(y_multi, p_multi)), 4)
            rec["qwk_opt_thresh"] = round(qwk, 4)
        return rec

    results = [
        summarize("Empirical Prior Baseline", oof_prior_multi, oof_prior_multi[:, 4]),
        summarize("Logistic Regression (Listing Features)", oof_lr_multi, oof_lr_long),
        summarize("LightGBM (Full Listing Features)", oof_lgb_multi, oof_lgb_long),
        summarize("CatBoost (Full Listing Features)", oof_cat_multi, oof_cat_long),
        summarize("Ensemble (50% LGB + 50% CatBoost)", oof_ens_multi, oof_ens_long),
        summarize("Browser Tiny-Tree JS (<120KB, 18 features)", None, oof_tiny_js_long),
    ]

    print("\n=== 5-FOLD RESCUER-GROUPED CV SUMMARY ===")
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))

    # Fit final Browser Tiny-Tree model on all data and export compact JSON
    final_tiny = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=75,
        learning_rate=0.06,
        max_depth=4,
        num_leaves=12,
        min_child_samples=40,
        colsample_bytree=0.8,
        subsample=0.85,
        random_state=42,
        verbose=-1,
    )
    final_tiny.fit(X_browser, y_long)
    dump = final_tiny.booster_.dump_model()
    compact_model = {
        "model_name": "PawCardZero-LongStay-TinyLGBM-v1",
        "target": "P(AdoptionSpeed == 4 | >100 days unadopted)",
        "features": BROWSER_FEATURES,
        "oof_auc_rescuer_grouped": round(float(roc_auc_score(y_long, oof_tiny_js_long)), 4),
        "oof_ece": round(float(compute_ece(y_long, oof_tiny_js_long)), 4),
        "trees": [export_lgb_tree_to_compact_dict(t["tree_structure"]) for t in dump["tree_info"]],
    }
    tiny_path = ARTIFACTS_DIR / "adoption_tiny_lgb.json"
    tiny_path.write_text(json.dumps(compact_model, separators=(",", ":")))
    tiny_kb = tiny_path.stat().st_size / 1024.0

    # Verify exact numerical equivalence between Python LightGBM and compact JS evaluator
    sample_X = X_browser.iloc[:200].values.astype(np.float64)
    py_preds = final_tiny.predict_proba(X_browser.iloc[:200])[:, 1]
    js_preds = eval_compact_model(compact_model, sample_X)
    max_diff = float(np.max(np.abs(py_preds - js_preds)))
    print(f"\nExported browser model: {tiny_path.name} ({tiny_kb:.1f} KB), max Python-vs-JS diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"JS export mismatch: {max_diff}"

    # Observational PhotoAmt association & care-cost economics
    df_eval = df.copy()
    df_eval["p_long_oof"] = oof_ens_long
    df_eval["exp_days_oof"] = (oof_ens_multi * EXPECTED_DAYS_BY_CLASS).sum(axis=1)
    df_eval["med_gap_rm"] = (
        (df_eval["Vaccinated"] != 1).astype(int) * 45.0
        + (df_eval["Dewormed"] != 1).astype(int) * 20.0
        + (df_eval["Sterilized"] != 1).astype(int) * 120.0
    )
    df_eval["care_budget_rm"] = (df_eval["exp_days_oof"] * RM_PER_DAY_BASE + df_eval["med_gap_rm"]).round(0)

    photo_buckets = pd.cut(df_eval["PhotoAmt"], bins=[-1, 0, 1, 3, 6, 100], labels=["0 photos", "1 photo", "2-3 photos", "4-6 photos", "7+ photos"])
    photo_assoc = (
        df_eval.groupby(photo_buckets, observed=False)
        .agg(
            count=("AdoptionSpeed", "size"),
            actual_long_stay_rate=("AdoptionSpeed", lambda s: round(float((s == 4).mean()), 4)),
            pred_long_stay_mean=("p_long_oof", lambda s: round(float(s.mean()), 4)),
            exp_days_mean=("exp_days_oof", lambda s: round(float(s.mean()), 1)),
        )
        .reset_index()
        .rename(columns={"PhotoAmt": "photo_bucket"})
    )
    print("\n=== OBSERVATIONAL PHOTO COUNT VS LONG-STAY RISK ===")
    print(photo_assoc.to_string(index=False))

    # Build curated offline Shelter Matching Catalog (top high-risk pets with photos across states)
    # 100% from official starter dataset (zero live PetFinder.my scraping!)
    df_eval["BreedName"] = df_eval["Breed1"].map(breeds).fillna("Mixed Breed")
    df_eval["StateName"] = df_eval["State"].map(states).fillna("Malaysia")
    candidates = df_eval[(df_eval["PhotoAmt"] >= 1) & (df_eval["p_long_oof"] >= 0.35)].copy()
    candidates = candidates.sort_values("p_long_oof", ascending=False)

    # Pick balanced top ~48 high-risk pets across Dogs & Cats and major states
    selected_rows = []
    for pet_type in [1, 2]:
        sub = candidates[candidates["Type"] == pet_type]
        # Up to 4 per top state, capped at 24 per species
        taken = 0
        for st, grp in sub.groupby("StateName"):
            for _, row in grp.head(3).iterrows():
                if taken >= 24:
                    break
                name = str(row["Name"]).strip() if pd.notna(row["Name"]) and str(row["Name"]).strip() else f"Shelter Friend #{str(row['PetID'])[:4].upper()}"
                desc_clean = re.sub(r"\s+", " ", str(row["Description"]) if pd.notna(row["Description"]) else "").strip()
                if len(desc_clean) > 160:
                    desc_clean = desc_clean[:157].rsplit(" ", 1)[0] + "..."
                needs = []
                if row["Vaccinated"] != 1:
                    needs.append({"label": "Core Vaccine", "rm": 45})
                if row["Dewormed"] != 1:
                    needs.append({"label": "Deworming", "rm": 20})
                if row["Sterilized"] != 1:
                    needs.append({"label": "Spay/Neuter", "rm": 120})
                needs.append({"label": f"{int(round(row['exp_days_oof']))}d Care & Food", "rm": int(round(row["exp_days_oof"] * RM_PER_DAY_BASE))})
                selected_rows.append({
                    "pet_id": str(row["PetID"]),
                    "name": name[:28],
                    "species": "Dog" if int(row["Type"]) == 1 else "Cat",
                    "breed": str(row["BreedName"]),
                    "age_months": int(row["Age"]),
                    "state": str(row["StateName"]),
                    "state_id": int(row["State"]),
                    "p_long_stay": round(float(row["p_long_oof"]), 3),
                    "expected_wait_days": int(round(float(row["exp_days_oof"]))),
                    "care_budget_rm": int(row["care_budget_rm"]),
                    "micro_needs": needs,
                    "photo_file": f"{row['PetID']}-1.jpg",
                    "blurb": desc_clean or "Awaiting a loving home via starter rescue dataset.",
                })
                taken += 1

    catalog_path = ARTIFACTS_DIR / "shelter_catalog.json"
    catalog_path.write_text(json.dumps({"source": "official_petfinder_adoption_prediction_starter_dataset", "count": len(selected_rows), "pets": selected_rows}, indent=2))
    print(f"Exported curated shelter catalog: {catalog_path.name} ({len(selected_rows)} high-risk starter pets)")

    # Save full metrics & OOF summary
    metrics_payload = {
        "cv_scheme": "5-Fold StratifiedGroupKFold grouped by RescuerID (0 overlap verified)",
        "n_rows": int(len(df)),
        "n_unique_rescuers": int(df["RescuerID"].nunique()),
        "long_stay_prevalence": round(float(y_long.mean()), 4),
        "models": results,
        "browser_tiny_model_kb": round(tiny_kb, 2),
        "browser_js_max_abs_diff": max_diff,
        "photo_observational_table": photo_assoc.to_dict(orient="records"),
    }
    (ARTIFACTS_DIR / "adoption_metrics.json").write_text(json.dumps(metrics_payload, indent=2))
    np.savez_compressed(
        ARTIFACTS_DIR / "adoption_oof.npz",
        y_multi=y_multi,
        y_long=y_long,
        oof_ens_multi=oof_ens_multi,
        oof_ens_long=oof_ens_long,
        oof_tiny_js_long=oof_tiny_js_long,
    )
    print("Saved adoption_metrics.json and adoption_oof.npz successfully.")


if __name__ == "__main__":
    main()
