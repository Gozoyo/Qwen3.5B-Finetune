# Ready-to-Record Video Scripts & Cue Sheets (ECE 386 / CS 372)

This guide contains word-for-word English spoken scripts and screen cues aligned with the exact syllabus specification (`2026-08-ECE386-Syllabus.pdf`, Pages 4–5).

---

## Pre-Recording Checklist (5 Minutes Before Recording)

1. Start the live Gradio dashboard on EPIC and forward port `7860` to your laptop:
   ```bash
   ssh -L 7860:localhost:7860 epic-gpu
   # On EPIC:
   cd /data/zhengyueguo/workspace/ece386_vlm_project
   export HOME=/data/zhengyueguo TMPDIR=/data/zhengyueguo/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   CUDA_VISIBLE_DEVICES=0 .venv/bin/python src/app_demo.py --port 7860
   ```
2. Open two Chrome tabs locally (or open the raw PNG files inside `docs/figures/` directly in full-screen Windows Photos):
   - Tab 1: `file:///C:/Users/gzy/Desktop/26Fall/CS372/Project/docs/demo_slides.html` (pure full-screen crisp image gallery, zero text-card clutter; press `F11` fullscreen and `Left/Right Arrow` keys to step through the 9 high-res PNGs).
   - Tab 2: `http://localhost:7860` (Gradio demo).
3. For **Video B (Technical Walkthrough)**, open VS Code in `C:\Users\gzy\Desktop\26Fall\CS372\Project` with `README.md`, `src/diag_baseline.py`, `src/zoom_pipeline.py`, `src/train_sft_ui_v2.py`, `src/train_dpo.py`, `src/eval_adapter.py`, `src/eval_out_of_sample.py`, `src/app_demo.py`, and `notebooks/error_and_ablation_analysis.ipynb` ready in tabs.

---

## Video A: Project Demo (3–5 Minutes, Non-Technical Pitch)

> **Syllabus rule check:** Show **NO code** in Video A. Focus on motivation, crisp full-screen visual figures, live running app, and headline results.

### [0:00 – 0:45] Problem & Why It Matters
**[SCREEN: Image 1 (`demo_ui_grounding_example.png`) -> Image 4 (`zoom_progression_1440p.png`)]**
> "Hi everyone! Modern AI assistants are getting remarkably good at chatting, yet when you ask a strong 9-billion-parameter vision-language model like Qwen3.5-9B to act as a desktop agent — clicking a tiny icon inside 4K Adobe Premiere, Photoshop, or SolidWorks CAD — it only succeeds **25.2%** of the time, and just **14.95%** on small icons. Why? Because standard models downscale huge 4K screens into a blurry 720p image, turning 15-pixel buttons into indistinct smears. Even surprisingly, if you simply zoom in deeper on the raw model, accuracy actually **collapses from 48.8% down to 32.4%** because the model loses global context. On top of that, when reading dense charts or tricky optical illusions, language priors frequently override what is actually in the pixels."

### [0:45 – 1:45] Visual Proof on Real Pro Software + Solution Intuition
**[SCREEN: Image 2 (`compare_6_photoshop.png`) -> Image 3 (`compare_3_davinci.png`)]**
> "You can see the exact problem on real professional tools here. First, in an unseen Adobe Photoshop screenshot, we ask the model to select the gradient tool. The base model — shown by the red dot — misses by 124.6 pixels, whereas our system zooms in and hits within **0.6 pixels**. Next, in this 3.5K DaVinci Resolve interface, the base model misses a tiny linked-selection icon by **1,322 pixels**, while our system lands right on the lock icon within **4.1 pixels**.
> "Instead of squinting once at a resized screen, Grounded Qwen3.5-9B mimics how a human uses a monitor: scanning globally, inspecting progressively tighter native crops, and taking a spatial medoid vote, backed by specialized leakage-free training blended into a 'LoRA Soup'. Across the full 396-task ScreenSpot-Pro benchmark, our lightweight 2-stage zoom mode uses **56.4% fewer input tokens** than feeding raw 4K frames (`1,858` vs `4,262` tokens) while still beating Base 4K accuracy (`65.91%` vs `59.85%`, `p=0.021`) and cutting median pixel error over 3x from `20.2` pixels down to **`6.1` pixels**."

### [1:45 – 3:20] Live Gradio App Walkthrough (`http://localhost:7860`)
**[SCREEN: Switch to Chrome Tab 2 (`http://localhost:7860`)]**
> "Let's test this live on our Gradio dashboard, which keeps the unmodified base model and our improved adapters loaded side-by-side."
> - *(Click Premiere example `[0]`: `"enable text shadow"`, ensure `5-Scale Multi-Crop Consensus` is checked, click **Compare Grounding**.)*
> "Here is an unseen 4K Adobe Premiere timeline. Notice how the **Red Dot** from Base Qwen3.5-9B misses above the target, while our **Orange Focus Window** locks onto the Appearance panel and our **Blue Dot** lands dead-center inside the tiny 'enable text shadow' checkbox."
> - *(Switch to Tab 2: **Anti-Hallucination Visual QA**, click a chart/table example, ensure **Enable Native-Res Evidence Zoom** and **Enable VCD Calibration** are checked, click **Compare Answers**.)*
> "In the second tab, we verify visual QA. Rather than guessing from blurry labels, our pipeline crops the relevant region at native resolution and runs calibrated Yes/No verification with Visual Contrastive Decoding, suppressing prior hallucinations."

### [3:20 – 4:15] Quantitative Results & Out-of-Sample Generalization
**[SCREEN: Image 5 (`full_screenspot_396.png`) -> Image 7 (`hallusion_oos_701.png`) -> Image 9 (`ood_robustness.png`)]**
> "Across all 396 tasks in ScreenSpot-Pro covering 8 professional applications, Grounded Qwen3.5-9B lifts accuracy by **+44.2 percentage points** over Base 720p (`29.80%` to **`73.99%`**) and beats even raw 4K single-pass (`59.85%`) by **+14.14 points** (McNemar `p = 3.1e-9`) — hitting **84.4%** on SolidWorks CAD, **75.5%** on Blender, and **85.2%** on PowerPoint. Across all 701 unseen out-of-sample HallusionBench questions, DPO v4 also stabilizes contrastive decoding (`74.89%` vs Base `69.04%` collapse, `p = 0.023`), and our model leads every baseline under blur, JPEG compression, low contrast, and occlusion. Thanks for watching!"

---

## Video B: Technical Walkthrough (6–8 Minutes, For ML Engineers & Graders)

> **Syllabus rule check:** Show code structure, explain how it works, point out exact ML concepts applied, and highlight technical challenges + key engineering contributions.

### [0:00 – 1:15] Repo Structure & Baseline Diagnostics (`src/diag_baseline.py`)
**[SCREEN: VS Code Explorer (`README.md`, `ATTRIBUTION.md`, `src/diag_baseline.py`)]**
> "Welcome to the technical walkthrough of Grounded Qwen3.5-9B. Our repository follows the standard layout with `src/` for all pipelines, `data/download_datasets.py` and `models/README.md` for dataset and LoRA metadata, `notebooks/` for executed error analysis, and `docs/figures/`.
> Let's start in `src/diag_baseline.py` (`evaluate_screenspot`, line 224; `evaluate_hallusion`, line 119). First, we diagnosed two silent evaluation pitfalls:
> 1. Enabling Qwen3.5 reasoning (`enable_thinking=True`) under tight token budgets caused 42% and 54% output truncation failures (`ablation_thinking_50`), collapsing accuracy to 26% and 36%, so we enforce `enable_thinking=False` (`run_inference`, line 49).
> 2. Unshuffled `HallusionBench` (`diag_hallusion_250`) only sampled `VS` rows (`84%`); adding deterministic `shuffle(seed=42)` exposed the true baseline of `75.2%` across all 8 subcategories, while `diag_200` revealed that 71.7% of `ScreenSpot-Pro` misses still fall within 400px of ground truth."

### [1:15 – 2:45] Active Multi-Scale Zoom & Architectural Bugs Fixed (`src/zoom_pipeline.py`, `src/exp_inference_upgrades.py`)
**[SCREEN: `src/zoom_pipeline.py` lines 39–172 & 290–497, plus `docs/figures/zoom_progression_1440p.png`]**
> "That spatial near-miss insight motivated `src/zoom_pipeline.py`. Early on, passing two images `[global, crop]` into Stage 2 collapsed UI grounding to **8%** due to global-versus-local coordinate confusion; switching to single-image native crops (`zoom_ground_ui`, line 107) plus tuning `crop_fraction=0.45` (`crop_fraction_ablation.png`) lifted Base to `38.4%` and `UI-SFT + DPO v2` to `56.0%`.
> Pushing deeper at 1440p revealed a key scientific contrast in `run_screenspot_3stage`: without fine-tuning, Base collapses `48.8% -> 44.8% -> 32.4%` as tight crops lose desktop context, whereas our SFT model climbs monotonically to `64.4%`. To eliminate single-crop drift, `multicrop_ground_ui` (line 290) evaluates 5 progressive scales (`1440p -> 0.55 -> 0.40 -> 0.28 -> 0.22`) and selects the weighted spatial medoid."

### [2:45 – 4:15] Leakage-Free SFT Scaling & 4-Way LoRA Soup (`src/train_sft_ui_v2.py`, `src/eval_adapter.py`)
**[SCREEN: `src/train_sft_ui_v2.py` lines 44–138 & 310–466, `src/eval_adapter.py` lines 52–77, `docs/figures/training_curves.png`]**
> "For training, we prevented data leakage strictly in `load_test_exclusions` and `BANNED_KEYWORDS` inside `src/train_sft_ui_v2.py`, excluding all 8 evaluation app names across `ScreenSpot-Pro`, `ShowUI-desktop`, `ScreenSpot-v2`, and `EasyR1-GUI`. To avoid the ~75 GB host RAM spike from pre-decoding 29k screenshots, `encode_jpeg_bounded` (line 55) stores bounded JPEG bytes and `render_view_sample` (line 107) synthesizes `global`, `medium_crop`, and `tight_crop` views lazily under 4 GB RAM, using 4-bit NF4 QLoRA (`r=32, alpha=64`) with assistant-only cross-entropy masking.
> Notice in `training_curves.png` how 12x pro-software upsampling (`UI-SFT Pro`) hit our best validation loss of `0.1989` at step 375 before overfitting (`0.2692`), while 6-corpus `UI-SFT v2` stayed steady at `0.2110`. In `src/eval_adapter.py`, `load_weighted_adapter_soup` (line 52) handles cross-rank merging (`r=16` + `r=32`) by scaling each `LoraLayer.scaling` before `merge_and_unload()`, forming our 4-way soup (`0.70*v1 + 0.30*pro_best + 0.25*v2_best + 1.0*dpo_v2`) that reaches **71.2%** (`icon: 58.88%`)."

### [4:15 – 5:45] Iterative DPO Alignment, VCD & Negative Results (`src/train_dpo.py`, `src/exp_inference_upgrades.py`)
**[SCREEN: `src/train_dpo.py` lines 44–279, `src/zoom_pipeline.py` lines 376–497]**
> "On HallusionBench, caption-focused `DPO v1` (`RLHF-V` alone) produced only `+0.11` reward margin and 0 binary flips. In `src/train_dpo.py`, we fixed `TRL 1.19.0` vision-preference schema mismatches and engineered `DPO v2` (`build_vlfeedback_records`, line 44, `+2.433` margin, `85.88%` reward accuracy) and `DPO v4` (`2,800` pairs mixing `ChartQA`, stitched `NLVR2` image pairs in `build_nlvr2_records`, `RLAIF-V`, `HA-DPO`, and `RLHF-V`). Paired with native-resolution cropping (`verify_vqa_native_pair`, `src/zoom_pipeline.py` line 407) and No-Image Visual Contrastive Decoding (`score_yes_no_logits_vqa`, line 376), `DPO v4` reached **93.94% on tables**, **86.87% VS** (and **88.89% VS** when souped with `VQA-Zoom-SFT`), and **80.0%** overall on the dev set.
> We also logged an important negative result in `run_hallusion_hybrid`: running free-form Chain-of-Thought on uncertain items (`|margin| < 1.5`) hurt accuracy (`80.0% -> 70.8%` Base, `79.2% -> 76.8%` DPO v4), confirming single-token calibrated logit scoring is superior here."

### [5:45 – 7:00] Out-of-Sample Generalization, OOD Stress Tests & Live App (`src/eval_out_of_sample.py`, `src/eval_ood.py`, `src/app_demo.py`)
**[SCREEN: `src/eval_out_of_sample.py`, `src/app_demo.py` lines 58–237, `notebooks/error_and_ablation_analysis.ipynb`]**
> "To guard against overfitting to our `[0:250]` development slice, `src/eval_out_of_sample.py` evaluated 100% of `ScreenSpot-Pro` (`n=396`) and 100% of non-dev `HallusionBench [250:951]` (`n=701`). On all 396 ScreenSpot-Pro tasks, Base 720p scores `29.80%`, Base Native 4K scores `59.85%` (`4,262` tokens), 2-Stage Zoom achieves `65.91%` with `56.4%` fewer tokens (`p=0.021` vs 4K), and our 4-way LoRA Soup + 5-Scale Multi-Crop hits **`73.99%`** (`p=3.1e-9` vs 4K; `78.77%` on blind `[250:396]`). On all 701 out-of-sample HallusionBench rows, aggressive VCD (`alpha=1.0`) drops Base by `-5.28` pts (`69.04%`), whereas `DPO v4` holds steady at `74.89%` (`+5.85` pts vs Base, McNemar `p=0.0230`).
> Finally, `src/eval_ood.py` and `tests/test_pipeline.py` verify robustness and geometry invariants, `src/app_demo.py` uses PEFT `add_weighted_adapter(..., combination_type="cat")` so `disable_adapter()` cleanly restores unmodified Base Qwen3.5-9B at runtime, and `notebooks/error_and_ablation_analysis.ipynb` reproduces every table and figure end-to-end. Thanks!"
