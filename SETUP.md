# Setup & Reproduction Instructions

## 1. Hardware & Software Requirements
- **GPU**: NVIDIA GPU with `>= 24 GB` VRAM (all experiments verified on Duke EPIC `amax` `RTX 4090 24 GB` nodes).
- **OS / Python**: Linux (EPIC server) or Windows, Python `3.10–3.12`, CUDA `12.x`.

## 2. Environment Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If system `/` or `/tmp` has restricted quota on shared lab servers (e.g., EPIC), redirect `HOME`, `TMPDIR`, and PyTorch CUDA allocator settings before running any script:

```bash
export HOME=/data/<user>
export TMPDIR=/data/<user>/tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR"
```

## 3. Model & Dataset Download
Place `Qwen/Qwen3.5-9B` under `models/Qwen3.5-9B/` (using Hugging Face or `modelscope` if HF egress is throttled):

```python
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download("Qwen/Qwen3.5-9B", local_dir="models/Qwen3.5-9B")
```

Expected Parquet data files:
- `data/raw/hallusion_image.parquet` (`HallusionBench` image split, `951` rows)
- `data/raw/screenspot_pro_00001.parquet`, `data/raw/screenspot_pro_00004.parquet` (`ScreenSpot-Pro` test shards)
- `data/raw/rlhf_v.parquet` (`RLHF-V`, `5,733` pairs)
- `data/raw/vlfeedback_00000.parquet` (`VLFeedback`, `8,918` pairs)
- `data/train_ui/screenspot_pro_00000.parquet` (`ScreenSpot-Pro` training shard; `src/train_sft_ui.py` & `src/train_sft_ui_v2.py` automatically exclude test apps and filenames)
- `data/external/` (scaled open-source training corpora): `ShowUI-desktop`, `ScreenSpot-v2`, `easyr1_10k_hard`, `easyr1_uground_4k9`, `easyr1_waveui_4k9`, `hadpo_train_00002.parquet`, `viscot_27k_00000..00003.parquet`, `rlaif_v_00000.parquet`, `chartqa_train_00000.parquet`, `nlvr2_balanced_dev.parquet`.

## 4. Reproducing Training & Evaluation

### Baseline Diagnostics
```bash
CUDA_VISIBLE_DEVICES=0 python src/diag_baseline.py \
  --model_path models/Qwen3.5-9B --benchmark all --max_samples 250 --shuffle_seed 42 \
  --out_dir outputs/diag_250
```

### Multi-Scale UI Grounding LoRA SFT (`UI-SFT v1`, `UI-SFT Pro`, `UI-SFT v2`)
```bash
# 1. UI-SFT v1 (non-overlapping ScreenSpot-Pro training shard)
CUDA_VISIBLE_DEVICES=0 python src/train_sft_ui.py \
  --model_path models/Qwen3.5-9B --train_dir data/train_ui --test_dir data/raw \
  --output_dir models/checkpoints/qwen35_9b_ui_sft \
  --max_raw_rows 350 --crops_per_row 2 --epochs 2 --grad_accum 8 --lr 1e-4 --use_4bit

# 2. UI-SFT Pro (desktop-only + 12x pro-software upsampling; best_adapter at step 375, val_loss=0.1989)
CUDA_VISIBLE_DEVICES=2 python src/train_sft_ui_v2.py \
  --model_path models/Qwen3.5-9B --output_dir models/checkpoints/qwen35_9b_ui_sft_pro \
  --pro_upsample 12 --desktop_only --max_showui 2000 --max_easyr1_hard 1200 \
  --max_uground 0 --max_waveui 0 --epochs 1 --grad_accum 16 --lr 1e-4 \
  --lora_r 32 --lora_alpha 64 --eval_every_steps 125 --use_4bit

# 3. UI-SFT v2 (full 6-corpus scaling across 29,916 multi-scale views; val_loss=0.2110)
CUDA_VISIBLE_DEVICES=3 python src/train_sft_ui_v2.py \
  --model_path models/Qwen3.5-9B --output_dir models/checkpoints/qwen35_9b_ui_sft_v2 \
  --max_showui 2500 --max_easyr1_hard 3500 --max_uground 1500 --max_waveui 1200 \
  --epochs 1 --grad_accum 16 --lr 1e-4 --lora_r 32 --lora_alpha 64 --eval_every_steps 150 --use_4bit
```

### Visual-Faithfulness LoRA DPO (`DPO v2`, `DPO v4`) & `VQA-Zoom-SFT`
```bash
# DPO v2 (RLHF-V + curated VLFeedback)
CUDA_VISIBLE_DEVICES=0 python src/train_dpo.py \
  --model_path models/Qwen3.5-9B --parquet_path data/raw/rlhf_v.parquet \
  --vlfeedback_path data/raw/vlfeedback_00000.parquet --vlfeedback_samples 600 --max_samples 250 \
  --output_dir models/checkpoints/qwen35_9b_dpo_v2 \
  --epochs 2 --batch_size 1 --grad_accum 8 --lr 2e-5 --beta 0.1 --lora_r 16 --lora_alpha 32 --use_4bit

# DPO v4 (ChartQA + stitched NLVR2 + RLAIF-V + HA-DPO + RLHF-V = 2,800 pairs)
CUDA_VISIBLE_DEVICES=1 python src/train_dpo.py \
  --model_path models/Qwen3.5-9B --parquet_path data/raw/rlhf_v.parquet --max_samples 200 \
  --hadpo_path data/external/hadpo_train_00002.parquet --hadpo_samples 400 \
  --rlaif_path data/external/rlaif_v_00000.parquet --rlaif_samples 600 \
  --chartqa_path data/external/chartqa_train_00000.parquet --chartqa_samples 800 \
  --nlvr2_path data/external/nlvr2_balanced_dev.parquet --nlvr2_samples 800 \
  --output_dir models/checkpoints/qwen35_9b_dpo_v4 \
  --epochs 2 --batch_size 1 --grad_accum 8 --lr 2e-5 --beta 0.1 --lora_r 16 --lora_alpha 32 --use_4bit

# VQA-Zoom-SFT (Visual-CoT + VLFeedback)
CUDA_VISIBLE_DEVICES=0 python src/train_vqa_zoom_sft.py \
  --model_path models/Qwen3.5-9B --output_dir models/checkpoints/qwen35_9b_vqa_zoom_sft \
  --max_viscot 3000 --max_vlf 800 --epochs 1 --grad_accum 16 --lr 1e-4 --use_4bit
```

### Champion Evaluations & OOD Stress Tests
```bash
# ScreenSpot-Pro Champion: 4-Way LoRA Soup + 5-Scale Multi-Crop (71.2%, n=250)
CUDA_VISIBLE_DEVICES=0 python src/exp_inference_upgrades.py \
  --mode screenspot_multicrop_v2 \
  --soup_adapters models/checkpoints/qwen35_9b_ui_sft/final_adapter:0.70 \
                  models/checkpoints/qwen35_9b_ui_sft_pro/best_adapter:0.30 \
                  models/checkpoints/qwen35_9b_ui_sft_v2/best_adapter:0.25 \
                  models/checkpoints/qwen35_9b_dpo_v2/final_adapter:1.0 \
  --global_max_pixels 3686400 --max_samples 250 \
  --out_dir outputs/exp_multicrop_v2_soup4_records_250

# HallusionBench: DPO v4 + No-Image VCD (80.0% overall / VS=86.87%, n=250)
CUDA_VISIBLE_DEVICES=1 python src/exp_inference_upgrades.py \
  --mode hallusion_vcd --prior_mode noimage \
  --adapter_path models/checkpoints/qwen35_9b_dpo_v4/final_adapter \
  --max_samples 250 --out_dir outputs/exp_vcd_noimage_dpo_v4_250

# OOD visual degradations with Champion 4-Way LoRA Soup + 5-Scale Multi-Crop (n=40)
CUDA_VISIBLE_DEVICES=0 python src/eval_ood.py \
  --soup_adapters models/checkpoints/qwen35_9b_ui_sft/final_adapter:0.70 \
                  models/checkpoints/qwen35_9b_ui_sft_pro/best_adapter:0.30 \
                  models/checkpoints/qwen35_9b_ui_sft_v2/best_adapter:0.25 \
                  models/checkpoints/qwen35_9b_dpo_v2/final_adapter:1.0 \
  --use_multicrop --max_samples 40 --out_dir outputs/ood_soup4_multicrop_40
```

> **Multi-GPU note:** If another process shares a `24 GB` GPU (`<21 GB` free), `bfloat16` evaluation may partially offload to CPU RAM; shard cleanly across two GPUs via `CUDA_VISIBLE_DEVICES=2,0`.

## 5. Generating Figures, Notebook, and Live Demo

```bash
# Generate all 6 analysis PNGs in docs/figures/
python src/plot_analysis.py

# Execute analysis notebook
jupyter nbconvert --to notebook --execute --inplace notebooks/error_and_ablation_analysis.ipynb

# Launch interactive Gradio demo on EPIC
CUDA_VISIBLE_DEVICES=0 python src/app_demo.py --port 7860
```

To view the remote EPIC Gradio dashboard from your local browser:
```bash
ssh -L 7860:localhost:7860 epic-gpu
# Open http://localhost:7860
```
