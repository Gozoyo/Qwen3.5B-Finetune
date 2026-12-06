# Models & LoRA Checkpoints

Base model weights (`Qwen/Qwen3.5-9B`) and binary `.safetensors` adapter weights are excluded via `.gitignore`.
Full training metric histories (`training_metrics.json`) for every run are tracked under `models/checkpoints/`.

## Base Model Download
```python
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download("Qwen/Qwen3.5-9B", local_dir="models/Qwen3.5-9B")
```

## Trained LoRA Adapters
| Checkpoint | Purpose | LoRA Config | Best Validation / Margin |
| :--- | :--- | :--- | :--- |
| `qwen35_9b_ui_sft/best_adapter` (`UI-SFT v1`) | Non-overlapping ScreenSpot-Pro multi-scale SFT | `r=16, alpha=32` | `val_loss=0.2167` |
| `qwen35_9b_ui_sft_pro/best_adapter` (`UI-SFT Pro`) | Desktop-only + `12x` pro-software upsampling (early stopped at step `375`) | `r=32, alpha=64` | `val_loss=0.1989` |
| `qwen35_9b_ui_sft_v2/best_adapter` (`UI-SFT v2`) | 6-corpus large-scale GUI SFT (`29,916` views) | `r=32, alpha=64` | `val_loss=0.2110` |
| `qwen35_9b_vqa_zoom_sft/best_adapter` | `Visual-CoT` Stage-1/2 + `VLFeedback` Yes/No SFT | `r=16, alpha=32` | `val_loss=0.5995` |
| `qwen35_9b_dpo_r16` (`DPO v1`) | Caption-only `RLHF-V` baseline (negative result) | `r=16, alpha=32` | `margin=+0.110` |
| `qwen35_9b_dpo_v2/final_adapter` (`DPO v2`) | Curated `VLFeedback` (`600`) + `RLHF-V` (`250`) | `r=16, alpha=32` | `margin=+2.433`, `85.88%` reward acc |
| `qwen35_9b_dpo_v3/final_adapter` (`DPO v3`) | `HA-DPO` + `VLFeedback` + `RLHF-V` | `r=16, alpha=32` | `margin=+2.368`, `84.26%` reward acc |
| `qwen35_9b_dpo_v4/final_adapter` (`DPO v4`) | `ChartQA` + stitched `NLVR2` + `RLAIF-V` + `HA-DPO` + `RLHF-V` (`2,800` pairs) | `r=16, alpha=32` | `margin=+1.986`, `75.38%` eval acc |

## Adapter Loading & Soup Composition
- Sequential / Soup inference loading: `load_model_with_adapters` and `load_weighted_adapter_soup` in [src/eval_adapter.py](../src/eval_adapter.py).
- Non-destructive Gradio runtime loading (`disable_adapter()` Base toggle): `load_demo_model` in [src/app_demo.py](../src/app_demo.py).
