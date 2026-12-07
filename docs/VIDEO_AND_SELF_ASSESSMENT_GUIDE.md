# Video Walkthroughs & Self-Assessment Guide (ECE 386 / CS 372)

> **Submission Checklist:** Confirm your public GitHub repository link, both videos, and any required course self-assessment documentation are submitted before the final project deadline. Update `README.md` -> `## Video Links` before your final push.

---

## 1. Self-Assessment Rubric Mapping (15 Machine Learning Items + General Sections)

Course cap: **103 / 100** (`Machine Learning <= 73 pts` across `<= 15 items`, `Following Directions <= 15 pts`, `Project Cohesion & Motivation <= 15 pts`). Below is exact, verified evidence you can cite directly in `self_assessment_template.docx`:

| # | Rubric Item | Verified Evidence in Repository |
| :---: | :--- | :--- |
| 1 | **Problem Formulation & Diagnostic Motivation** | `src/diag_baseline.py` quantified base `Qwen3.5-9B` failures (`n=250` each): `25.2%` on `ScreenSpot-Pro` (`14.95%` icon) with `200.7 px` median miss distance (`docs/figures/screenspot_miss_distance.png`), and `75.2%` on shuffled `HallusionBench` (`55.26%` illusions, `docs/figures/hallusion_subcategories.png`). |
| 2 | **Iterative Coarse-to-Fine Multi-Crop Consensus Architecture** | `src/zoom_pipeline.py` & `src/exp_inference_upgrades.py` evolve 2-stage zoom (`25.2% -> 38.4%`) into `1440p` 3-stage iterative zoom (`64.4%`) and 5-scale spatial medoid consensus (`multicrop_ground_ui`: **`71.2%`** on `ScreenSpot-Pro`), plus native-res VQA crop + VCD (`75.2% -> 80.0%` on `HallusionBench`). |
| 3 | **Two Architectural Collapse Discoveries & Fixes** | (a) Two-image Stage-2 `[global, crop]` collapsed to `8.0%` vs single-image `42.0%`; (b) at `1440p`, unadapted Base **collapsed monotonically** `48.8% -> 44.8% -> 32.4%` (`-16.4%`) as zoom stripped context, whereas multi-scale SFT climbed `61.6% -> 62.8% -> 64.4%` (`zoom_progression_1440p.png`). |
| 4 | **Leakage-Free Large-Scale Data Pipeline (`<4 GB` RAM)** | `src/train_sft_ui.py` & `src/train_sft_ui_v2.py` enforce `BANNED_KEYWORDS` exclusion across all 8 test apps across 6 open-source corpora (`ShowUI-desktop`, `ScreenSpot-v2`, `EasyR1-GUI`, `ScreenSpot-Pro`) using bounded JPEG-bytes lazy decoding (`<4 GB` RAM vs `75 GB` naive decode). |
| 5 | **3-Scale Jittered View Synthesis & Pro Upsampling** | `train_sft_ui_v2.py` renders `global (1600x900)`, `medium_crop (0.35-0.55)`, and `tight_crop (0.18-0.30)`. Isolating `12×` pro-software upsampling (`UI-SFT Pro`) lowered `val_loss` from `0.2167 -> 0.1989` (step `375`), while 6-corpus `UI-SFT v2` stabilized at `0.2110` across `29,916` views. |
| 6 | **Weighted 4-Way LoRA Soup Composition (`71.2%`)** | `eval_adapter.py` (`load_weighted_adapter_soup`) linearly combines `0.70*UI-SFT v1 + 0.30*UI-SFT Pro (best) + 0.25*UI-SFT v2 (best) + 1.0*DPO v2`, lifting `ScreenSpot-Pro (n=250)` to **`71.2%`** (`+46.0` pts over Base; `icon: 14.95% -> 58.88%`, `CAD: 84.42%`, `Dev: 68.89%`, `Scientific: 64.86%`). |
| 7 | **Iterative DPO (`v1 -> v2 -> v4`) & `VQA-Zoom-SFT`** | `DPO v1` (`+0.11` margin) -> `DPO v2` (`VLFeedback+RLHF-V`, `+2.433` margin, `85.88%` acc) -> `DPO v4` (`2,800` pairs across `ChartQA`, stitched `NLVR2`, `RLAIF-V`, `HA-DPO`, `RLHF-V`, `+1.986` margin), reaching **`table=93.94%`**, `chart=86.84%`, `VS=86.87%` (and **`VS=88.89%`** when souped with `VQA-Zoom-SFT` + VCD). |
| 8 | **Visual Contrastive Decoding (`VCD`) & Native-Crop Pair Verification** | `exp_inference_upgrades.py` (`hallusion_vcd`, `hallusion_pair_refine`) & `verify_vqa_native_pair` combine full-res original crops `[img_1024, crop_orig]` with No-Image VCD prior subtraction (`80.0%` overall; monotonic gain `78.0% -> 80.0%` for `DPO v4`). |
| 9 | **Negative Result Analysis (CoT Overthinking & Interference)** | Confidence-gated free-form CoT on uncertain `HallusionBench` items (`\|margin\| < 1.5`) hurt Base (`80.0% -> 70.8%`) and `0.65×DPO v4` (`79.2% -> 76.8%`), proving single-token calibrated logit VCD outperforms CoT; plus task-routing avoids `UI-SFT`/`DPO` interference on `VD`. |
| 10 | **Full-Benchmark Validation & Overfitting Check (`src/eval_out_of_sample.py`)** | Evaluated **100% of `ScreenSpot-Pro` (`n=396`)**: Base `720p=29.80%`, Base `4K=59.85%` (`4,262` tok), `2-Stage Zoom=65.91%` (`1,858` tok = **`56.4%` token savings vs 4K**, McNemar `p=0.021`), **`4-Way Soup + Multi-Crop = 73.99%`** (`p=3.10e-9` vs 4K; blind `[250:396] = 78.77%`). On **100% of non-dev `HallusionBench [250:951]` (`n=701`)**, Base collapses `-5.28` pts under VCD `alpha=1.0` (`69.04%`) whereas **`DPO v4` holds `74.89%`** (`+5.85` pts, `p=0.0230`). |
| 11 | **Out-of-Distribution (OOD) Visual Degradation Stress Testing** | `src/eval_ood.py` (`n=40`, `ood_robustness.png`) shows our **4-Way LoRA Soup + 5-Scale Multi-Crop** leads every variant across all 4 conditions: `clean` (`25.0% -> 47.5%`), `blur_jpeg` (`27.5% -> 42.5%`), `low_contrast` (`35.0% -> 50.0%`), and `occlusion` (`25.0% -> 47.5%`). |
| 12 | **Sampling Bias Fix (Shuffled Evaluation Protocol)** | Caught unshuffled `HallusionBench` (`outputs/diag_hallusion_250`) evaluating only `VS` rows (`84.0%`); implemented deterministic `shuffle(seed=42)` across `diag_baseline.py`, `eval_zoom.py`, and `eval_adapter.py` to cover all 8 subcategories (`VD` + `VS`). |
| 13 | **Error Analysis & Statistical Visualization Suite** | `src/plot_analysis.py` (`240 DPI`), `tests/test_pipeline.py` (8 unit tests), and `notebooks/error_and_ablation_analysis.ipynb` produce 10 verified figures (`docs/figures/*.png`), 95% Wilson CIs, and exact two-sided McNemar tests across full `n=396` & `n=701`. |
| 14 | **Interactive Two-Tab Gradio Comparison System** | `src/app_demo.py` uses PEFT `add_weighted_adapter(..., combination_type="cat")` across `ui_soup` + `dpo_v4` so `disable_adapter()` cleanly isolates Base `Qwen3.5-9B`, verified live (`Gradio HTTP status: 200`, `11.42s` Multi-Crop UI / `3.07s` VCD VQA). |
| 15 | **Clean Modular Reproducibility, Unit Tests & Attribution** | Full `src/`, `tests/test_pipeline.py`, `data/`, `models/`, `notebooks/`, `docs/`, `SETUP.md`, `requirements.txt`, `ATTRIBUTION.md`, and per-file `# AI Attribution:` docstrings covering every external model, dataset, library, and manually debugged component. |

---

## 2. Video Recording Scripts

### Video A: Project Demo (3–5 min, non-technical overview)
- **0:00–0:45 — Problem & Motivation:** Show a dense 4K Adobe Premiere / CAD screenshot (`docs/figures/demo_ui_grounding_example.png`) and an optical illusion / chart from `HallusionBench`. Explain why standard 9B VLMs struggle when 4K UIs are compressed to `1280x720` (`25.2%` accuracy).
- **0:45–1:45 — High-Level Solution (Visual Metaphor):** Explain the coarse-to-fine 5-scale "glance, zoom, and spatial vote" pipeline (`Multi-Crop Consensus`), specialized high-resolution practice (`UI-SFT`), weighted LoRA soup (`0.70/0.30/0.25/1.0`), and visual-evidence calibration (`DPO v4` + `VCD`).
- **1:45–3:30 — Live Gradio Demo Walkthrough (`ssh -L 7860:localhost:7860 epic-gpu`):**
  - Open **Tab 1 (UI Grounding)**: load an unseen Premiere example, click **Compare Grounding**, point out the **Red Dot** (Base miss), **Orange Focus Window**, and **Blue Dot** (4-Way LoRA Soup + 5-Scale Multi-Crop exact hit).
  - Open **Tab 2 (Anti-Hallucination Visual QA)**: load a dense chart (`World War II deaths`), toggle **Enable Native-Res Evidence Zoom** + **Enable VCD Calibration**, and compare `DPO v4 + VCD` against Base.
- **3:30–4:30 — Results Summary:** Walk through `docs/figures/ablation_comparison.png` and `docs/figures/zoom_progression_1440p.png` (`25.2% -> 71.2%` on `ScreenSpot-Pro`; `75.2% -> 80.0%` overall / `VS = 88.89%` on `HallusionBench`) and wrap up with real-world GUI agent applications.

### Video B: Technical Walkthrough (5–10 min, code & ML engineering)
- **0:00–1:30 — Baseline Diagnostics & Root Causes:** Walk through `src/diag_baseline.py` (`enable_thinking=False`, `shuffle_seed=42`, `screenspot_miss_distance.png` showing `71.7%` of misses within `400px`, `ablation_thinking_50` truncation).
- **1:30–3:30 — Multi-Scale Zoom Pipeline & Failure Fixes:** Show `src/zoom_pipeline.py` & `src/exp_inference_upgrades.py` (`zoom_ground_ui`, `multicrop_ground_ui`), explain why two-image Stage 2 scored `8%`, why unadapted Base collapses at `1440p` (`48.8% -> 32.4%`), and how 5-scale spatial medoid lifts accuracy to `71.2%`.
- **3:30–5:30 — Scaled SFT, Weighted LoRA Soup, & DPO v4:** Walk through `src/train_sft_ui.py` & `src/train_sft_ui_v2.py` (strict zero-leakage filtering, `<4 GB` JPEG-bytes lazy decoding, `UI-SFT Pro` `val_loss=0.1989`, `UI-SFT v2` `val_loss=0.2110`), `load_weighted_adapter_soup`, `src/train_dpo.py` (`TRL 1.19.0`, `ChartQA`+stitched `NLVR2`+`RLAIF-V`+`HA-DPO` `DPO v4`), and `VCD` (`hallusion_vs_vcd_progression.png`).
- **5:30–7:30 — Unified Evaluation, OOD & Task-Routing:** Show `src/eval_adapter.py`, `src/eval_ood.py` (`docs/figures/ood_robustness.png` showing 4-Way LoRA Soup leading every corruption), CoT overthinking negative result (`80.0% -> 70.8%`), and `load_demo_model` (`combination_type="cat"`) in `src/app_demo.py`.
- **7:30–8:30 — Notebook & Reproducibility:** Scroll briefly through the executed `notebooks/error_and_ablation_analysis.ipynb` and `SETUP.md`.
