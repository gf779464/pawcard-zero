# PawCard Zero — On-Device AI Pet Studio & Zero-Cost Shelter Fundraising

**Live Working Demo (`$0/mo` Static Edge):** https://gf779464.github.io/pawcard-zero/  
**Competition:** [Kaggle — PetFinder.my: AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)  
**Target Tracks:** Main Track · Budget Deployment Award · Premium Feature Award

> **Core Premise:** Standard *"Donate Now"* buttons fail to inspire everyday pet owners, while cloud GPU/VLM APIs burn shelter funds as traffic scales. **PawCard Zero** runs 100% inside the user's browser via quantized ONNX/WASM (`6.07 MB` vision backbone, `41 ms` in Chrome WASM, `$0/mo` hosting & inference). Pet owners get a genuinely joyful photo-appeal coach, guarded auto-enhancer, and magazine-cover studio — voluntarily tipping **RM 10 (~$2.50)** to unlock a 4K watermark-free pack that directly funds a **visually matched high-risk long-stay shelter pet**.

---

## Key Verified Results

| Pillar | Model / Method | Verified Metric | Edge Deployment |
|---|---|---|---|
| **Long-Stay Risk (`14,993` pets)** | 5-Fold `RescuerID` StratifiedGroupKFold (0 rescuer overlap) — LightGBM + CatBoost | **AUC `0.7566`**, Brier `0.1667`, ECE `0.0130`, QWK `0.3869` | **`33.1 KB`** pure-JS Tiny-Tree (`AUC 0.7350`, `<1.8e-5` Python diff) |
| **Multi-Task Vision (`9,912` photos)** | 5-Fold `MobileNetV3-Large` (Pawpularity + 12 Composition Flags + 64-d Embedding) | **OOF RMSE `18.66`** (vs `20.58` 12-flag tabular baseline), **12-Flag Mean AUROC `0.8462`** | **`6.07 MB` FP16W ONNX**, `11.2 ms` 1-thread CPU / **`41 ms` Chrome WASM** |
| **Guarded Pixel Counterfactuals (`n=400`)** | Browser Canvas transforms verified live by on-device ONNX (zero regressions) | **Mean `+1.55` pts**, **P90 `+3.83` pts**, `48.5%` improved `≥+1.0 pt` | Runs 100% on client Canvas |
| **3-Layer Anti-Abuse Gate (`n=500`)** | Pixel Entropy/Laplacian + 64-bit dHash Duplicate + ONNX 64-d OOD Cosine Gate | **F1 `0.9921`**, **100.0% attack interception** across 5 attack vectors, **1.6% FRR** | `0 ms` server overhead |
| **Operating Cost (`1k–100k MAU`)** | Static GitHub/Cloudflare Pages + client-side ONNX | **`$0 / mo`** vs `$69–$2,445 / mo` cloud GPU/VLM API | Net `$72–$7,200 / mo` @ 3% conv. |

---

## Repository Structure

- `src/train_adoption_model.py` — Zero-leakage 5-fold `RescuerID`-grouped CV modeling, calibration, observational photo-count analysis, `33.1 KB` JS tree export, and starter-dataset shelter catalog builder.
- `src/train_pawpularity_onnx.py` — Honest 12-flag tabular baselines vs 5-fold multi-task `MobileNetV3-Small` / `MobileNetV3-Large` vision training and ONNX export.
- `src/build_fp16_onnx.py` — FP16-weight / FP32-compute ONNX compression solving MobileNetV3 depthwise-conv dynamic INT8 degradation (`12.08 MB → 6.07 MB`, `0.0175` mean drift).
- `src/eval_uplift_antiabuse_and_plots.py` — Pixel-space counterfactual uplift (`n=400`), 500-image 3-layer anti-abuse benchmark, starter shelter embedding index, unit economics ledger, and 4 publication figures.
- `webapp/` — Pure-static React + TypeScript + Tailwind + `onnxruntime-web/wasm` application (Owner Studio, Shelter Photo Coach & 1.4 KB Embed Generator, Validation & Economics Lab).
- `figures/` — Diagnostic charts and real Chrome WASM screenshots.

---

## Compliance & Scientific Honesty

- **Zero live scraping:** All shelter profiles and thumbnails come strictly from the official Kaggle starter datasets (`petfinder-adoption-prediction` & `petfinder-pawpularity-score`).
- **Sandbox checkout:** Micro-tip payments are clearly labeled sandbox simulations designed to demonstrate local Malaysian rails (Touch 'n Go eWallet / FPX / Card) without handling live credentials.
- **Causal transparency:** Predicted Pawpularity uplift reflects learned visual correlates of engagement via the ONNX model; true causal adoption lift requires a live randomized A/B test on PetFinder.my.
