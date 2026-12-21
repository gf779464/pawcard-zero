# PawCard Zero: Turning Everyday Pet Photos into Zero-Overhead Shelter Funding via On-Device ONNX

**Live Working Demo (`$0/mo` Static Edge):** https://gf779464.github.io/pawcard-zero/  
**Public Kaggle Notebook:** https://www.kaggle.com/code/wlkkty/pawcard-zero-on-device-ai-fundraising  
**Open-Source Code (MIT License):** https://github.com/gf779464/pawcard-zero  
**Target Tracks:** Main Track · Budget Deployment Award ($5k) · Premium Feature Award ($5k)

---

## 1. The Fundraising Problem We Solve

Animal shelters and platforms like **PetFinder.my** face two structural bottlenecks:
1. **Donor Fatigue on Static Appeals:** Standard *"Donate Now"* buttons ask visitors to give out of guilt without offering immediate personal utility. Most Kaggle prototypes in this competition focus solely on predicting *which* animal is slowest to adopt, leaving unsolved *why* an everyday pet owner will happily spend RM 10–25 (~$2.50–$5.50).
2. **Cloud AI Burn Rate Kills Shelter Margins:** Running server-side GPU or Vision-LLM APIs for pet photo coaching costs `$69/mo` at `1,000 MAU` and balloons to **`$2,445/mo` at `100,000 MAU`**, turning a fundraising tool into a recurring liability for non-profits.

**PawCard Zero** solves both simultaneously with a **100% client-side, zero-server web studio**:
- **For Everyday Pet Owners (Premium Feature Engine):** Upload a photo of your own dog or cat → our browser-side **`6.07 MB` FP16-weight ONNX model** runs in **`41 ms` in Chrome WASM** (`0` bytes sent to any server) to score photo appeal, diagnose 12 composition attributes, run a **Guarded Pixel-Space Auto-Enhancer** (verified live by the ONNX model so edits never regress quality), and render magazine-cover / Pet ID posters directly on Canvas. Previews are free; tipping **RM 10 (~$2.50)** via a local Malaysian sandbox rail (Touch 'n Go / FPX / Card) unlocks the watermark-free 4K studio pack and allocates 100% of net proceeds to a **visually matched high-risk long-stay shelter pet** (*"Your pet's Shelter Twin"*).
- **For Shelters & PetFinder.my (Zero-Maintenance B2B Mode):** Shelter staff get the same photo coach free forever plus a **`33.1 KB` pure-JS LightGBM triage model** that estimates long-stay risk (`>100 days unadopted`) and concrete care needs (vaccine / deworming / spay-neuter / daily food), exporting a **`1.4 KB` zero-backend HTML fundraising micro-widget** ready to embed on any listing page.

---

## 2. Data Science & Modeling Methodology (30/30 Rubric Alignment)

All modeling uses strictly the two official competition starter datasets (**zero live PetFinder.my scraping**).

### 2.1 Zero-Leakage Shelter Long-Stay Triage (`petfinder-adoption-prediction`, `14,993` pets)
- **Leakage Discovery:** Auditing `train.csv` (`5,595` unique `RescuerID`s, top single rescuer = `459` pets) against `test.csv` (`3,972` pets) reveals **exact `0` `RescuerID` overlap**. Any random K-Fold leaks rescuer templates and inflates CV.
- **Validation Protocol:** Strict **5-Fold `StratifiedGroupKFold(groups=RescuerID)`** with zero rescuer overlap asserted on every fold, using only listing-time features (explicitly excluding rescuer ID frequencies). Target: long-stay risk `P(AdoptionSpeed == 4 | >100 days unadopted)` (`28.0%` prevalence, `4,197` pets).

| Model (5-Fold Rescuer-Grouped CV) | Long-Stay ROC-AUC | LogLoss | Brier | ECE (10-bin) | 5-Class QWK | Edge Footprint |
|---|---:|---:|---:|---:|---:|---|
| Empirical Prior Baseline | `0.4997` | `0.5929` | `0.2016` | `0.0000` | `0.0000` | — |
| Regularized Logistic Regression | `0.7446` | `0.5163` | `0.1708` | `0.0135` | `0.3701` | — |
| LightGBM (Full Listing Features) | `0.7524` | `0.5082` | `0.1676` | `0.0121` | `0.3844` | — |
| CatBoost (Full Listing Features) | `0.7541` | `0.5075` | `0.1676` | `0.0108` | `0.3777` | — |
| **50/50 LightGBM + CatBoost Ensemble** | **`0.7566`** | **`0.5057`** | **`0.1667`** | **`0.0130`** | **`0.3869`** | Offline catalog scoring |
| **Browser Tiny-Tree JS (18 intake features)** | **`0.7350`** | `0.5226` | `0.1735` | `0.0210` | — | **`33.1 KB` pure JSON** (`1.75e-5` parity) |

- **Observational Photo Readiness Signal:** Pets listed with `0` photos suffer a **`62.5%`** observed long-stay rate (`76.1` est. days), dropping to `32.9%` with `1` photo, `29.3%` with `2–3` photos, `25.2%` with `4–6` photos, and **`17.4%`** with `7+` photos.

### 2.2 Honest Pawpularity Baseline, Multi-Task Edge Vision & Quantization Ablation (`9,912` photos)
- **Honest Tabular Baseline:** Under 5-Fold StratifiedKFold (10 quantile bins), all 12 binary composition metadata flags achieve `Ridge RMSE = 20.5929` and `LightGBM RMSE = 20.5822` (`Spearman ρ = 0.0386`) versus constant mean `20.5912`. **Metadata flags alone carry near-zero predictive variance — visual pixels are essential.**
- **Single-Pass Multi-Task Edge Vision (`MultiTaskEdgePawNet`):** Embeds ImageNet normalization inside the ONNX graph and outputs **3 heads in one forward pass**: (1) `Pawpularity` regression, (2) 12-attribute composition probabilities (`mean AUROC = 0.8462`: `Human 0.958`, `Occlusion 0.948`, `Info 0.945`, `Collage 0.933`, `Near 0.915`, `Face 0.868`, `Eyes 0.834`, `Blur 0.767`), and (3) a **64-d L2-normalized visual embedding** for OOD gating and Shelter Twin matching.
- **Quantization Ablation Discovery (Why We Rejected Naive Dynamic INT8):**

| Vision Backbone (5-Fold CV) | 5F OOF RMSE | 12-Flag Mean AUC | ONNX Format | File Size | Val-300 RMSE | Drift vs PyTorch | 1-Thread CPU |
|---|---:|---:|---|---:|---:|---:|---:|
| `MobileNetV3-Small` | `19.0958` | `0.8421` | FP32 | `4.00 MB` | `19.3873` | `0.0000` | `5.08 ms` |
| `MobileNetV3-Small` | `19.0958` | `0.8421` | Dynamic INT8 | `1.17 MB` | `22.6111` *(+3.22!)* | `9.7948` | `6.17 ms` |
| `MobileNetV3-Small` | `19.0958` | `0.8421` | FP16-Weight | `2.02 MB` | `19.3847` | `0.0436` | `4.89 ms` |
| `MobileNetV3-Large` | **`18.6580`** | **`0.8462`** | FP32 | `12.08 MB` | `18.3210` | `0.0000` | `11.36 ms` |
| `MobileNetV3-Large` | `18.6580` | `0.8462` | Dynamic INT8 | `3.24 MB` | `18.7892` *(+0.47)* | `4.6816` | `13.24 ms` |
| **`MobileNetV3-Large` (Deployed)** | **`18.6580`** | **`0.8462`** | **FP16-Weight (`FP16W`)** | **`6.07 MB`** | **`18.3192`** | **`0.0175`** | **`11.23 ms`** *(41 ms Chrome WASM)* |

Dynamic INT8 severely degraded MobileNetV3 depthwise-separable convolutions. Storing weights in **IEEE-754 FP16 with FP32 runtime Cast (`FP16W`)** cut download size by **50%** (`12.08 MB → 6.07 MB`) with virtually zero numerical drift (`0.0175`) and universal single-thread WASM browser compatibility (zero `SharedArrayBuffer` headers needed).

### 2.3 Guarded Pixel-Space Counterfactual Photo Uplift (`n = 400` Held-Out Photos)
Rather than inventing fake linear deltas on binary flags, we apply deterministic browser-Canvas transforms directly to held-out validation pixels and re-score them through our deployed `FP16W` ONNX model:
- Blind `Unsharp Deblur`: **`-0.94` pts** mean delta (blind filters can harm photos!)
- Blind `Auto Exposure`: **`0.00` pts** mean delta
- Blind `Smart Golden Crop`: **`+0.45` pts** mean delta
- **PawCard Guarded Auto-Enhance** (evaluates candidate edits live in-browser and accepts ONLY non-regressing edits): **`+1.55` pts mean uplift**, **`+3.83` pts at P90**, **`48.5%`** of photos improved by `≥ +1.0` pt, **`0%` regressions**.

---

## 3. Impact, Viability & 3-Layer Anti-Abuse Safeguards (30/30 Rubric Alignment)

To protect donor trust and prevent spam/bot farming of impact certificates without a paid backend, every upload passes a **3-Layer Client-Side Integrity Gate** (`0 ms` server cost), benchmarked on **500 uploads** (`250` unseen validation pet photos + `250` attacks across 5 vectors):
1. **Layer 1 — Pixel Entropy, Variance & Laplacian Sharpness:** Blocks blank/solid banners, random noise, and extreme blur/blackout uploads.
2. **Layer 2 — 64-Bit Perceptual `dHash` Duplicate Detector (Hamming ≤ 6):** Stops near-duplicate re-upload farming.
3. **Layer 3 — ONNX 64-d Pet Manifold Cosine Gate (`p01` cutoff `0.2413`):** Piggybacks at `0 ms` extra latency on the main vision forward pass to reject out-of-distribution non-pet screenshots/ads.

- **Verified Benchmark:** **Precision `0.9843` · Attack Recall `100.0%` · F1 `0.9921` · Real-Pet False Rejection Rate `1.6%` (`4/250`)**, with **`100.0%` interception across all 5 attack vectors** (Blank/Solid, Random Noise, Text Banner Spam, Severe Blur/Blackout, Near-Duplicate Farm). Judges can test all attack vectors live with one click inside the web app.

---

## 4. Operating Cost & Unit Economics (`$0/mo` Budget Deployment)

Both the `6.07 MB` ONNX model and `33.1 KB` JS risk tree are cached locally in the user's browser and served via static CDN (GitHub Pages / Cloudflare Pages free tier).

| Monthly Active Users (MAU) | PawCard Zero Hosting + AI | Comparable Cloud GPU/VLM API | Gross Raised @ 3% Conv. (`$2.50`) | Net to Shelters (after ~4% local FPX/eWallet fee) | Equivalent Shelter Care-Days (RM 5/day) |
|---:|---:|---:|---:|---:|---:|
| **1,000 MAU** | **`$0 / mo`** | `$69 / mo` | `$75 / mo` | **`$72 / mo` (RM 317)** | `63 days/mo` |
| **10,000 MAU** | **`$0 / mo`** | `$285 / mo` | `$750 / mo` | **`$720 / mo` (RM 3,168)** | `634 days/mo` |
| **100,000 MAU** | **`$0 / mo`** | `$2,445 / mo` | `$7,500 / mo` | **`$7,200 / mo` (RM 31,680)** | `6,336 days/mo` |

Even at conservative `1%` conversion on `10,000 MAU`, PawCard Zero stays net-positive (`+$240/mo`), whereas a cloud GPU/VLM architecture loses money (`-$35/mo`).

---

## 5. Honest Limitations & Production Roadmap

1. **Observational vs. Causal Uplift:** Both our ONNX counterfactual photo uplift (`+1.55` pts) and photo-count long-stay association (`62.5% → 17.4%`) measure predictive/associational signals from historical starter data; true causal adoption acceleration requires a randomized A/B test on PetFinder.my.
2. **Sandbox Checkout:** Payment flows simulate Malaysian Touch 'n Go / FPX / Card rails transparently without collecting real credentials; production integration simply swaps the sandbox handler for a standard Stripe/Billplz webhook issuing signed receipt tokens.
3. **Cold-Start Download:** First-time visitors download ~`6.07 MB` ONNX weights + ~`3.8 MB` gzipped WASM runtime (~`10 MB` once, cached permanently thereafter); we also provide our `2.02 MB` `MobileNetV3-Small FP16W` artifact for ultra-low-bandwidth 3G fallback.
