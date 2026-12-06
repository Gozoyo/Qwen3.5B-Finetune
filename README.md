# Grounded Qwen3.5-9B: Mitigating Small-Target Blindness and Visual Hallucinations via Multi-Scale Zoom Perception, LoRA Soup, and DPO

An applied multimodal machine learning system that diagnoses and dramatically improves `Qwen/Qwen3.5-9B` on high-resolution professional UI grounding (`ScreenSpot-Pro`: **`25.2% -> 71.2%`**, **`+46.0` percentage points**) and hallucination-prone visual question answering (`HallusionBench`: **`75.2% -> 80.0%`** overall, **`VS = 78.79% -> 88.89%`**, **`table = 93.94%`**) through iterative coarse-to-fine spatial consensus zoom, leakage-free multi-scale LoRA supervised fine-tuning, weighted LoRA soup composition, Direct Preference Optimization (DPO), and Visual Contrastive Decoding (VCD).

## What it Does

General-purpose vision-language models lose fine-grained spatial precision when 4K/5K desktop interfaces are downscaled into a single global pass (`25.2%` baseline accuracy on `ScreenSpot-Pro`, with `14.95%` on icons) and even collapse monotonically (`48.8% -> 44.8% -> 32.4%` at `1440p`) when naively zooming deeper without adaptation, while VQA passes hallucinate when language priors override subtle visual details (`75.2%` on shuffled `HallusionBench`). This system fixes both failure modes with four modular components: (1) a 5-scale coarse-to-fine spatial medoid consensus pipeline (`src/zoom_pipeline.py`) that searches `1440p -> 0.55 -> 0.40 -> 0.28 -> 0.22` crops (`multicrop_ground_ui`); (2) leakage-free multi-scale QLoRA supervised fine-tuning (`src/train_sft_ui.py`, `src/train_sft_ui_v2.py`) across `ScreenSpot-Pro`, `ShowUI-desktop`, `ScreenSpot-v2`, and `EasyR1-GUI` composed via exact weight-space 4-Way LoRA Soup merging (`src/eval_adapter.py`); (3) visual-evidence DPO alignment (`DPO v2`/`DPO v4` in `src/train_dpo.py` trained on `VLFeedback`, `RLHF-V`, `HA-DPO`, `RLAIF-V`, `ChartQA`, and stitched `NLVR2`) paired with native-resolution crop verification and No-Image Visual Contrastive Decoding (`verify_vqa_native_pair`); and (4) an interactive two-tab Gradio dashboard (`src/app_demo.py`) supporting instant toggling between unmodified Base `Qwen3.5-9B` (`disable_adapter()`) and the grounded/aligned pipelines with visual overlays.

## Quick Start

> Full installation, dataset preparation, EPIC GPU cache setup, and training/evaluation commands are in [SETUP.md](SETUP.md).

```bash
pip install -r requirements.txt

# 1. Baseline diagnostic evaluation
python src/diag_baseline.py --benchmark all --max_samples 250 --shuffle_seed 42 --out_dir outputs/diag_250

# 2. Champion 4-Way LoRA Soup + 5-Scale Multi-Crop (71.2% on ScreenSpot-Pro, n=250)
python src/exp_inference_upgrades.py \
  --mode screenspot_multicrop_v2 \
  --soup_adapters models/checkpoints/qwen35_9b_ui_sft/final_adapter:0.70 \
                  models/checkpoints/qwen35_9b_ui_sft_pro/best_adapter:0.30 \
                  models/checkpoints/qwen35_9b_ui_sft_v2/best_adapter:0.25 \
                  models/checkpoints/qwen35_9b_dpo_v2/final_adapter:1.0 \
  --global_max_pixels 3686400 --max_samples 250 \
  --out_dir outputs/exp_multicrop_v2_soup4_records_250

# 3. HallusionBench Native-Res Crop + VCD Calibration (80.0% overall / VS=86.87% with DPO v4)
python src/exp_inference_upgrades.py \
  --mode hallusion_vcd --prior_mode noimage \
  --adapter_path models/checkpoints/qwen35_9b_dpo_v4/final_adapter \
  --max_samples 250 --out_dir outputs/exp_vcd_noimage_dpo_v4_250

# 4. Generate figures and launch Gradio demo
python src/plot_analysis.py
python src/app_demo.py --port 7860
```

## Video Links

- **Project Demo (3–5 min, non-technical overview):** *Pending recording / upload — see [videos/](videos/) and [docs/VIDEO_AND_SELF_ASSESSMENT_GUIDE.md](docs/VIDEO_AND_SELF_ASSESSMENT_GUIDE.md).*
- **Technical Walkthrough (5–10 min, architecture & code):** *Pending recording / upload — see [videos/](videos/) and [docs/VIDEO_AND_SELF_ASSESSMENT_GUIDE.md](docs/VIDEO_AND_SELF_ASSESSMENT_GUIDE.md).*

## Evaluation

All quantitative evaluations were executed on Duke EPIC `RTX 4090` (`24 GB`) GPUs in `bfloat16` with `enable_thinking=False` and strict zero test-app leakage (`premiere`, `quartus`, `solidworks`, `stata`, `blender`, `davinci`, `photoshop`, `powerpoint` excluded from all SFT datasets).

### 1. ScreenSpot-Pro Grounding Progression (`n=250`)

| Model / Inference Variant | Overall | Icon | Text | CAD / Creative / Dev / Sci | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Base Qwen3.5-9B (`1280x720`)** | `25.2%` | `14.95%` | `32.87%` | `—` | Severe downscaling blindness (`200.7 px` median miss) |
| **UI-SFT v1 (`1280x720`, Single-Pass)** | `33.6%` | `23.36%` | `41.26%` | `—` | SFT alone adds `+8.4` pts |
| **Base + 3-Stage Zoom (`1440p`, Stage 3)** | `32.4%` | `—` | `—` | `—` | **Collapses** `48.8% -> 44.8% -> 32.4%` without SFT (`-16.4%`) |
| **Base + 2-Stage Zoom (`720p`, `0.45`)** | `38.4%` | `27.10%` | `46.85%` | `—` | Training-free `+13.2` pts over single-pass |
| **UI-SFT v1 + DPO v2 + 2-Stage Zoom (`720p`)** | `56.0%` | `40.19%` | `67.83%` | `—` | `70` Stage-1 misses recovered, only `12` broken |
| **UI-SFT v1 + DPO v2 + 3-Stage Zoom (`1440p`)** | `64.4%` | `—` | `—` | `—` | Climbs `61.6% -> 62.8% -> 64.4%` (`+32.0%` over Base Stage 3) |
| **UI-SFT v1 + DPO v2 + Multi-Crop v1 (`1440p`)** | `68.0%` | `46.73%` | **`83.92%`** | `—` | Cluster consensus across `1440p, 0.45, 0.30, 0.18` |
| **Soup (`v1:0.75 + Pro:0.35 + DPOv2`) + Multi-Crop v2** | `69.6%` | `52.34%` | `81.12%` | `83.1 / 63.7 / 66.7 / 54.1%` | Crosses `50%` icon barrier |
| **Soup4 (`v1 + Pro + v2_final + DPOv2`) + Multi-Crop v2** | `70.4%` | `57.01%` | `80.42%` | `84.4 / 62.6 / 66.7 / 64.9%` | `cluster_consensus = 70.0%` |
| **Champion 4-Way LoRA Soup (`v1:0.70+Pro:0.30+v2:0.25+DPOv2:1.0`) + 5-Scale Multi-Crop** | **`71.2%`** | **`58.88%`** | `80.42%` | **`84.4 / 63.7 / 68.9 / 64.9%`** | **`+46.0` pts over Base** (`+43.9` pts icon gain) |

### 2. HallusionBench Anti-Hallucination Progression (`n=250`, `seed=42`)

| Model / Inference Variant | Overall | VD | VS | Highlights (`table / chart / ocr / figure`) |
| :--- | :---: | :---: | :---: | :--- |
| **Base Single-Pass (`720p`)** | `75.2%` | `71.52%` | `80.81%` | Baseline visual-language prior conflict |
| **DPO v2 (`VLFeedback+RLHF-V`, Single-Pass)** | `75.6%` | `72.85%` | `79.80%` | `+22x` reward margin (`+2.433`) over DPO v1 (`+0.110`) |
| **Base + 2-Stage Zoom (`crop=0.50`)** | `79.2%` | **`76.82%`** | `82.83%` | `illusion: 55.3%->63.2%`, `figure: 83.3%->91.7%` |
| **Base + Native-Res Pair Zoom (`[img_1024, crop_orig]`)** | **`80.0%`** | `76.16%` | `83.84%` | Full-resolution cropping from original image |
| **DPO v4 (`ChartQA+NLVR2+RLAIF+HADPO`) + Zoom** | `78.8%` | `73.51%` | `86.87%` | **`table=93.94%`**, `figure=87.5%`, `ocr=87.1%`, `chart=86.84%` |
| **DPO v4 + No-Image VCD (`fused a=1.0`)** | **`80.0%`** | `72.19%` | `86.87%` | Monotonic VCD gain (`78.0% -> 80.0%`) |
| **`0.65*DPO v4 + 0.25*VQA-SFT` + No-Image VCD** | `79.6%` | `68.21%` | **`88.89%`** | **`+8.1` pts VS gain** (`VS` specialist configuration) |

**Negative Results & Diagnostic Discoveries:**
- **Coarse-to-fine collapse without SFT**: Base `Qwen3.5-9B` drops `48.8% -> 44.8% -> 32.4%` at `1440p` as zoomed windows strip global desktop context; multi-scale jittered-crop LoRA reverses the slope to `61.6% -> 62.8% -> 64.4%`.
- **Single-token logit VCD vs. free-form CoT**: Running CoT on uncertain `HallusionBench` predictions (`|margin| < 1.5`) hurt Base (`80.0% -> 70.8%`) and `0.65*DPO v4` (`79.2% -> 76.8%`), proving single-token calibrated `logP(Yes)-logP(No)` + No-Image VCD outperforms free-form CoT.
- **Token-budget truncation (`enable_thinking=True`)**: Increased latency 5–8× (`n=50`) and caused `21/50` and `27/50` unparsed outputs (`26.0%` / `36.0%`).

### 3. Hyperparameter Tuning & OOD Robustness

| Experiment | Configuration / Condition | Accuracy | Key Finding |
| :--- | :--- | :---: | :--- |
| **Crop Fraction Sweep (`n=50`)** | `0.25 / 0.35 / 0.45` | `18.0% / 30.0% / 42.0%` | `0.45` best trade-off (`icon 4% -> 36%`) |
| **OOD Stress Test (`n=40`)** | `Clean` (Base / SFT+DPO+Zoom / **4-Way Soup+MultiCrop**) | `25.0% / 42.5% / 47.5%` | **`+22.5` pts** over Base |
| **OOD Stress Test (`n=40`)** | `Blur + JPEG (q=25)` | `27.5% / 37.5% / 42.5%` | **`+15.0` pts** over Base |
| **OOD Stress Test (`n=40`)** | `Low Contrast` (dimmed) | `35.0% / 42.5% / 50.0%` | **`+15.0` pts** over Base (`UI-SFT Pro` also `50.0%`) |
| **OOD Stress Test (`n=40`)** | `Distractor Occlusion` | `25.0% / 42.5% / 47.5%` | **`+22.5` pts** over Base |

### 4. Strict Out-of-Sample Held-Out Validation (`src/eval_out_of_sample.py`)

To guard against overfitting hyperparameters (`crop_fraction`, VCD `alpha`, and LoRA soup weights) on the `[0:250]` development slice, we evaluated untouched held-out slices excluded from both training and tuning:

| Held-Out Split | Model Variant | Overall | Sub-Metrics / Notes |
| :--- | :--- | :---: | :--- |
| **`ScreenSpot-Pro [250:396]` (`n=146`, unseen `photoshop`, `powerpoint`, `davinci` tail)** | `Base (720p)` | `37.67%` | `icon=12.50%`, `text=57.32%`, `photoshop=50.98%`, `powerpoint=40.74%` |
| **`ScreenSpot-Pro [250:396]` (`n=146`)** | `UI-SFT + DPO v2 + Zoom (720p)` | `73.97%` | `+36.30` pts (`icon=54.69%`, `text=89.02%`, `powerpoint=79.63%`) |
| **`ScreenSpot-Pro [250:396]` (`n=146`)** | **`4-Way LoRA Soup + 5-Scale Multi-Crop`** | **`78.77%`** | **`+41.10` pts** (`icon=60.94%`, `text=92.68%`, `photoshop=78.43%`, **`powerpoint=85.19%`**) |
| **`HallusionBench [250:550]` (`n=300`, `seed=42`)** | `Base (Single-Pass Logit)` | `75.67%` | `VD=71.20%`, `VS=83.49%` (note: aggressive `VCD a=1.0` overfit dev set and dropped Base to `69.33%`) |
| **`HallusionBench [250:550]` (`n=300`, `seed=42`)** | **`DPO v4 (Single-Pass Logit)`** | **`77.00%`** | **`+1.33` pts** (`VD=73.30%`, `VS=83.49%`; stays steady `75.3–75.7%` across `VCD a=0..1.0`, **`VS=84.40%`** with `pair_020`) |

### 5. Head-to-Head Quality, Speed & Token Efficiency Across All 8 Pro Apps (`n=24`)

Measured on `GPU 0` across 3 targets per app (`2` icons + `1` text across `Blender`, `DaVinci`, `Photoshop`, `PowerPoint`, `Premiere`, `Quartus`, `SolidWorks`, `Stata`) in `outputs/showcase_compare/head2head_summary.json`:

| Configuration | Accuracy | Median / Mean Error | Latency | Avg Input Tokens | Key Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Base Qwen3.5-9B (720p Single)`** | `33.33%` | `59.9 / 258.4 px` | `1.41 s` | `948.2` | Fast but misses small pro icons |
| **`Base Qwen3.5-9B (Native 4K Single)`** | `62.50%` | `15.5 / 168.2 px` | `2.39 s` | `4,260.7` | High visual-token cost (`4.5x`) |
| **`Ours LoRA Soup (720p Single)`** | `50.00%` | `23.8 / 91.8 px` | **`1.35 s`** | **`948.2`** | `+16.7` pts over Base `720p` at equal tokens |
| **`Ours LoRA Soup + 2-Stage Zoom (720p)`** | `66.67%` | **`3.0 / 56.2 px`** | `2.71 s` | **`1,844.3`** | **`56.7%` fewer tokens than Native 4K**, `5x` tighter median error (`3.0 px`) |
| **`Ours LoRA Soup + 5-Scale Multi-Crop`** | **`79.17%`** | **`3.2 / 52.1 px`** | `7.41 s` | `6,339.2` | Peak precision mode (`+45.8` pts over `720p` Base) |

### 6. Diagnostic Figures & Live Visual Overlays

![Ablation Comparison](docs/figures/ablation_comparison.png)

![1440p Multi-Scale Zoom Dynamics](docs/figures/zoom_progression_1440p.png)

![HallusionBench VCD Progression](docs/figures/hallusion_vs_vcd_progression.png)

![Training Curves](docs/figures/training_curves.png)

| Baseline Error & Hallusion Breakdown | Crop Sweep & OOD Stress Tests |
| :---: | :---: |
| ![Miss Distance](docs/figures/screenspot_miss_distance.png) | ![Crop Fraction](docs/figures/crop_fraction_ablation.png) |
| ![Hallusion Subcategories](docs/figures/hallusion_subcategories.png) | ![OOD Robustness](docs/figures/ood_robustness.png) |

**Visual Overlays (`Red` = Base `Qwen3.5-9B` miss, `Orange` = Focus crop, `Blue` = Grounded Improved hit, `Green` = Ground Truth):**

- **Adobe Photoshop (`2560x1440`, unseen app) — `"select gradient tool"` (`124.6 px` Base miss -> `0.6 px` hit):**  
  ![Photoshop Comparison](docs/figures/compare_6_photoshop.png)
- **DaVinci Resolve (`3456x2234`) — `"linked selection"` (`1,322.1 px` Base miss -> `4.1 px` hit):**  
  ![DaVinci Comparison](docs/figures/compare_3_davinci.png)
- **Adobe Premiere (`"enable text shadow"`):**  
  ![Gradio UI Grounding Example](docs/figures/demo_ui_grounding_example.png)

## Individual Contributions

- **Zhengyue Guo:** *Update before final submission with complete breakdown of experimental design, training pipelines, evaluation, and demo/walkthrough deliverables.*
- **Partner (if applicable):** *Add partner contributions or remove if solo project prior to final submission.*
