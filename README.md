# Grounded Qwen3.5-9B: Mitigating Small-Target Blindness and Visual Hallucinations via Multi-Scale Zoom Perception, LoRA Soup, and DPO

Qwen3.5-9B misses small buttons on 4K/5K professional-software screenshots and is easily swayed by language priors on image questions. This project adds multi-scale zoom inference, leakage-free QLoRA fine-tuning merged into a weighted LoRA soup, and DPO with no-image contrastive decoding on top of the frozen base model, raising `ScreenSpot-Pro` accuracy from `29.80%` (720p) and `59.85%` (native 4K) to `73.99%` on all `396` tasks (McNemar `p=3.1e-9` vs 4K), and keeping `HallusionBench` accuracy at `74.89%` under contrastive decoding where the base model drops to `69.04%` (`n=701` held-out).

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

# 3. Full ScreenSpot-Pro (n=396) & Held-Out HallusionBench (n=701) evaluation + unit tests
python -m unittest discover -s tests -v
python src/eval_out_of_sample.py --task screenspot --mode zoom --single_max_pixels 921600 --start_idx 0 --end_idx 396 --soup_adapters models/checkpoints/qwen35_9b_ui_sft/final_adapter:0.70 models/checkpoints/qwen35_9b_ui_sft_pro/best_adapter:0.30 models/checkpoints/qwen35_9b_ui_sft_v2/best_adapter:0.25 models/checkpoints/qwen35_9b_dpo_v2/final_adapter:1.0 --out_dir outputs/full_ss_soup4_2stage_396
python src/eval_out_of_sample.py --task screenspot --mode single --single_max_pixels 921600 --start_idx 0 --end_idx 396 --out_dir outputs/full_ss_base_720p_396
python src/eval_out_of_sample.py --task screenspot --mode multicrop --start_idx 0 --end_idx 396 --soup_adapters models/checkpoints/qwen35_9b_ui_sft/final_adapter:0.70 models/checkpoints/qwen35_9b_ui_sft_pro/best_adapter:0.30 models/checkpoints/qwen35_9b_ui_sft_v2/best_adapter:0.25 models/checkpoints/qwen35_9b_dpo_v2/final_adapter:1.0 --out_dir outputs/full_ss_soup4_multicrop_396
python src/eval_out_of_sample.py --task hallusion --mode pair_vcd --start_idx 250 --end_idx 951 --out_dir outputs/full_hb_base_pair_vcd_701
python src/eval_out_of_sample.py --task hallusion --mode pair_vcd --start_idx 250 --end_idx 951 --adapter_path models/checkpoints/qwen35_9b_dpo_v4/final_adapter --out_dir outputs/full_hb_dpov4_pair_vcd_701

# 4. Generate figures and launch Gradio demo
python src/plot_analysis.py
python src/app_demo.py --port 7860
```

## Video Links

- **Project Demo (`4:57`, 1440p, non-technical overview):** [`videos/project_demo.mp4`](videos/project_demo.mp4)
- **Technical Walkthrough (`9:54`, 1440p, architecture & code):** [`videos/technical_walkthrough.mp4`](videos/technical_walkthrough.mp4)

## Evaluation

All quantitative evaluations were executed on Duke EPIC `RTX 4090` (`24 GB`) GPUs in `bfloat16` with `enable_thinking=False`. Evaluation splits `screenspot_pro_00001.parquet` + `screenspot_pro_00004.parquet` (`n=396` across 8 pro applications) are strictly disjoint from all training data: `train_sft_ui.py` and `train_sft_ui_v2.py` exclude every test application (`premiere`, `quartus`, `solidworks`, `stata`, `blender`, `davinci`, `photoshop`, `powerpoint`) and image filename across both `screenspot_pro_00000.parquet` and external grounding corpora.

Configurations in §1–§3 were chosen on the development slice `[0:250]`; the raw records of every sweep behind those choices are kept in [`outputs/dev_sweeps_0_250/`](outputs/dev_sweeps_0_250/README.md), with a table mapping each folder to the row it supports.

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

### 4. 100% Full-Benchmark & Strict Out-of-Sample Evaluation (`src/eval_out_of_sample.py`)

Hyperparameters (`crop_fraction`, VCD `alpha`, LoRA soup weights) were tuned only on the development slice `ScreenSpot-Pro [0:250]` / `HallusionBench (seed=42)[0:250]`. Every row below is a single `src/eval_out_of_sample.py` run over the stated split (output folder in parentheses), reported with 95% Wilson CIs and exact two-sided McNemar $p$-values on paired per-sample hits. We also report the never-tuned tail `ScreenSpot-Pro [250:396]` (`n=146`) separately:

| Benchmark / Split | Variant | Accuracy (Hits/Total) | 95% Wilson CI | Median Error | Avg Tokens / Lat. | Statistical Significance & Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ScreenSpot-Pro` Full (`n=396`)** | `Base (720p, 1-Pass)` (`full_ss_base_720p_396`) | `29.80%` (`118/396`) | `[25.50, 34.48]%` | `93.1 px` | `~950` / `1.69s` | `icon=14.04%`, `text=41.78%` |
| **`ScreenSpot-Pro` Full (`n=396`)** | `Base (Native 4K, 1-Pass)` (`full_ss_base_4k_396`) | `59.85%` (`237/396`) | `[54.95, 64.56]%` | `20.2 px` | `4,262` / `4.67s` | `icon=44.44%`, `text=71.56%` (`8.29M px`) |
| **`ScreenSpot-Pro` Full (`n=396`)** | **`4-Way Soup + 2-Stage Zoom (720p)`** (`full_ss_soup4_2stage_396`) | **`65.91%`** (`261/396`) | `[61.11, 70.40]%` | **`6.1 px`** | **`1,858`** / `5.58s` | **`56.4%` fewer tokens than 4K**; `p=0.021` vs 4K, `p=2.0e-33` vs 720p |
| **`ScreenSpot-Pro` Full (`n=396`)** | **`4-Way Soup + 5-Scale Multi-Crop`** (`full_ss_soup4_multicrop_396`) | **`73.99%`** (`293/396`) | `[69.45, 78.07]%` | **`3.3 px`** | `5-pass` / `8.66s` | `icon=59.65%`, `text=84.89%`; **`p=3.1e-9` vs 4K**, `p=2.5e-44` vs 720p |
| **`ScreenSpot-Pro [250:396]` (`n=146`, blind tail; rows 250–395 of the three runs above)** | `Base 720p` / `Base 4K` / **`Soup4 Multi-Crop`** | `37.67%` / `74.66%` / **`78.77%`** | `[71.44, 84.62]%` | `—` / `9.4` / `— px` | `5,302` tok (4K) | Blind `photoshop`/`powerpoint` (`85.19%`), `icon=60.94%`, `text=92.68%` |
| **`HallusionBench [250:951]` (`n=701`, OOS)** | `Base (Single Logit)` (`full_hb_base_pair_vcd_701`) | `74.32%` (`521/701`) | `[70.96, 77.42]%` | `—` | `—` | **`fused_vcd a=1.0` collapses `-5.28` pts to `69.04%` (`484/701`)** |
| **`HallusionBench [250:951]` (`n=701`, OOS)** | **`DPO v4 (Single Logit / Fused VCD)`** (`full_hb_dpov4_pair_vcd_701`) | **`75.18%` (`527/701`)** | `[71.85, 78.23]%` | `—` | `—` | **Holds `74.89%` (`525/701`) at `a=1.0` (`+5.85` pts vs Base, McNemar `93` vs `52` discordant, `p=8.3e-4`)**; single-logit gain over Base (`+0.86` pts) is not significant (`p=0.44`) |

**Per-Application `ScreenSpot-Pro` (`n=396`) Accuracy (`Base 720p` -> `Base Native 4K` -> `2-Stage Zoom` -> `5-Scale Multi-Crop`):**
- `SolidWorks` (`n=77`): `14.3% -> 49.4% -> 67.5% -> 84.4%` (`+70.1` pts over 720p, `+35.0` pts over 4K)
- `DaVinci` (`n=44`): `15.9% -> 56.8% -> 65.9% -> 72.7%`
- `Blender` (`n=49`): `32.7% -> 59.2% -> 73.5% -> 75.5%`
- `Quartus` (`n=45`): `31.1% -> 57.8% -> 60.0% -> 68.9%`
- `Stata` (`n=37`): `35.1% -> 48.6% -> 54.1% -> 64.9%`
- `Premiere` (`n=39`): `23.1% -> 38.5% -> 41.0% -> 46.2%`
- `Photoshop` (`n=51`): `51.0% -> 80.4% -> 76.5% -> 78.4%`
- `PowerPoint` (`n=54`): `40.7% -> 83.3% -> 77.8% -> 85.2%`

### 5. Single-GPU Latency & Multi-Pass Token Profiling (`n=24` Qualitative Showcase)

Controlled single-GPU timing (`outputs/showcase_compare/head2head_summary.json`, `3` targets per app = `24` balanced samples) isolates exact token and latency scaling (accuracy significance is established on full `n=396` above):

| Configuration | Balanced Accuracy (`n=24`) | Median / Mean Error | Single-GPU Latency | Measured Input Tokens | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Base Qwen3.5-9B (720p Single)`** | `33.33%` | `59.9 / 258.4 px` | `1.41 s` | `948.2` | Fast baseline |
| **`Base Qwen3.5-9B (Native 4K Single)`** | `62.50%` | `15.5 / 168.2 px` | `2.39 s` | `4,260.7` | Expensive global tokens |
| **`Ours LoRA Soup (720p Single)`** | `50.00%` | `23.8 / 91.8 px` | **`1.35 s`** | **`948.2`** | Equal tokens, `+16.7` pts |
| **`Ours LoRA Soup + 2-Stage Zoom (720p)`** | `66.67%` | **`3.0 / 56.2 px`** | `2.71 s` | **`1,844.3`** | Token-efficient balanced mode |
| **`Ours LoRA Soup + 5-Scale Multi-Crop`** | **`79.17%`** | **`3.2 / 52.1 px`** | `7.41 s` | `6,339.2` | Maximum precision mode |

### 6. Diagnostic Figures & Live Visual Overlays

![100% ScreenSpot-Pro (n=396) Accuracy & Apps](docs/figures/full_screenspot_396.png)

![HallusionBench OOS [250:951] (n=701) VCD Robustness](docs/figures/hallusion_oos_701.png)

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

### 7. References & Relation to Prior Work

- K. Li et al., *ScreenSpot-Pro: GUI Grounding for Professional High-Resolution Computer Use*, 2025. [arXiv:2504.07981](https://arxiv.org/abs/2504.07981)
- T. Guan et al., *HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion in Large Vision-Language Models*, CVPR 2024. [arXiv:2310.14566](https://arxiv.org/abs/2310.14566)
- R. Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
- S. Leng et al., *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*, CVPR 2024. [arXiv:2311.16922](https://arxiv.org/abs/2311.16922)
- E. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685); T. Dettmers et al., *QLoRA*, NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- M. Wortsman et al., *Model Soups*, ICML 2022. [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)
- P. Wu & S. Xie, *V\*: Guided Visual Search as a Core Mechanism in Multimodal LLMs*, CVPR 2024. [arXiv:2312.14135](https://arxiv.org/abs/2312.14135); J. Zhang et al., *MLLMs Know Where to Look: Training-free Perception of Small Visual Details*, ICLR 2025. [arXiv:2502.17422](https://arxiv.org/abs/2502.17422)

**What is new here.** Prior zoom/crop methods (V\*, ViCrop) are training-free and use one crop chosen by search or attention. We show that on 4K professional UIs, naive deeper zooming *hurts* the untrained model (`48.8% -> 44.8% -> 32.4%`), fix this with leakage-free multi-scale crop SFT, and combine five crop scales with a spatial-medoid vote over a weighted LoRA soup; on the hallucination side, DPO is used specifically to make no-image VCD safe to apply at full strength.

## Individual Contributions

- **Zhengyue Guo:** Designed and executed the end-to-end research, engineering, training, evaluation, and demo pipeline — including baseline diagnostic failure analysis (`diag_baseline.py`), 2-stage and 5-scale spatial medoid active zoom (`zoom_pipeline.py`, `exp_inference_upgrades.py`), zero-leakage multi-scale QLoRA SFT and weighted LoRA Soup composition (`train_sft_ui.py`, `train_sft_ui_v2.py`, `eval_adapter.py`), multi-stage DPO and VCD visual-evidence alignment (`train_dpo.py`, `train_vqa_zoom_sft.py`), OOD stress testing (`eval_ood.py`), strict out-of-sample generalization validation (`eval_out_of_sample.py`), unit testing (`tests/test_pipeline.py`), interactive Gradio dashboard (`app_demo.py`), visualization scripts, and executed analysis notebook.
