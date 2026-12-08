# Attribution

## Pretrained Models
- **`Qwen/Qwen3.5-9B`** (Alibaba Cloud / Qwen Team, downloaded via ModelScope `Qwen/Qwen3.5-9B`)

## Datasets & Benchmarks
- **`ScreenSpot-Pro`** (`likaixin/ScreenSpot-Pro`): high-resolution desktop GUI grounding benchmark (`00000` train shard strictly filtered against `00001`/`00004` test apps & filenames).
- **`HallusionBench`** (`rayguan/HallusionBench`): visual-illusion (`VD`) and language-conflict (`VS`) VQA hallucination benchmark (`951` image rows across `8` subcategories).
- **`ShowUI-desktop`** (`showlab/ShowUI-desktop` via ModelScope): large-scale desktop GUI grounding dataset (`7,496` rows), filtered against test app keywords.
- **`ScreenSpot-v2`** (`OS-Copilot/ScreenSpot-v2` via ModelScope): cross-platform desktop/web/mobile GUI grounding training images (`334` desktop, `437` web, `501` mobile), filtered against test keywords.
- **`EasyR1-GUI`** (`easyr1_10k_hard`, `easyr1_uground_4k9`, `easyr1_waveui_4k9` via ModelScope): high-resolution multi-domain GUI grounding subsets, filtered against test keywords.
- **`RLHF-V`** (`openbmb/RLHF-V-Dataset` / `llamafactory/RLHF-V`): fine-grained multimodal human correction preference pairs (`5,733` pairs).
- **`VLFeedback`** (`MMInstruction/VLFeedback`): multimodal preference dataset filtered to high-contrast `Visual Faithfulness` binary-verification pairs (`rating gap >= 3`).
- **`HA-DPO`** (`ha-dpo` via ModelScope & HuggingFace `binary_qa` / `desc_qa`): hallucination-aware Yes/No visual preference pairs (`2,626` `binary_qa` pairs).
- **`Visual-CoT`** (`ohjoonhee/Visual-CoT-27k-SFT-Sharegpt`): bounding-box-annotated Stage-1/Stage-2 VQA reasoning & crop pairs (`3,000` samples used in `VQA-Zoom-SFT`).
- **`RLAIF-V`** (`trl-lib/rlaif-v`), **`ChartQA`** (`HuggingFaceM4/ChartQA`), and **`NLVR2`** (`lmms-lab/NLVR2`): preference, chart QA Yes/No, and side-by-side stitched visual-comparison pairs for `DPO v4`.

## Open-Source Libraries
- PyTorch, Hugging Face `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `bitsandbytes`, `qwen-vl-utils`, `modelscope`, `Pillow`, `numpy`, `pandas`, `matplotlib`, `tqdm`, `gradio`, `jupyter` / `nbformat`.

## AI Development Tools & Engineering Attribution

In accordance with course policy, AI coding assistance was used during development alongside manual engineering, experimentation, and debugging on EPIC GPUs. Specific per-module breakdown:

- **`src/diag_baseline.py`**: AI-assisted scaffolding for dataset loading, JSONL logging, and failure image export; manually debugged Qwen3.5 `enable_thinking=False` chat-template behavior, coordinate JSON extraction, and `shuffle_seed` sampling after discovering unshuffled `HallusionBench` sliced only `VS` examples.
- **`src/zoom_pipeline.py`**: AI-assisted skeleton for coarse-to-fine cropping; manually diagnosed and redesigned Stage 2 from a two-image `[global, crop]` prompt (`8%` accuracy) to single-image native crops (`zoom_ground_ui`), and later added 5-scale spatial medoid grounding (`multicrop_ground_ui`, reaching `71.2%`) and native-resolution VQA verification (`verify_vqa_native_pair`).
- **`src/train_sft_ui.py` & `src/train_sft_ui_v2.py`**: AI-assisted QLoRA training loop boilerplate; manually implemented strict `test_apps` / `test_filenames` / `BANNED_KEYWORDS` zero-leakage filtering, bounded JPEG-bytes lazy decoding (`<4 GB` system RAM vs `75 GB` naive decode), 3-scale view expansion (`global`, `medium_crop`, `tight_crop`), `12×` pro-software upsampling (`UI-SFT Pro`, `val_loss=0.1989`), and full 6-corpus scaling (`UI-SFT v2`, `29,916` views).
- **`src/train_dpo.py` & `src/train_vqa_zoom_sft.py`**: AI-assisted TRL DPO / SFT scripts; manually debugged `TRL 1.19.0` breaking API changes, engineered `VLFeedback` pair curation (`DPO v2`), expanded `DPO v3`/`DPO v4` across `HA-DPO`, `RLAIF-V`, `ChartQA`, and stitched side-by-side `NLVR2` pairs, and implemented two-stage `Visual-CoT` VQA Zoom SFT.
- **`src/exp_inference_upgrades.py`, `src/eval_zoom.py` & `src/eval_adapter.py`**: Customized sequential adapter composition, exact weighted LoRA soup merging (`load_weighted_adapter_soup`), 3-stage `1440p` and 5-scale spatial medoid consensus grounding (`screenspot_multicrop_v2`), No-Image VCD calibration (`hallusion_vcd`), native-res pair sweeps (`hallusion_pair_refine`), and confidence-gated CoT ablations (`hallusion_hybrid`).
- **`src/eval_ood.py`**: AI-assisted corruption harness (`blur_jpeg`, `low_contrast`, `occlusion`) extended with `--soup_adapters` and `--use_multicrop` stress testing.
- **`src/app_demo.py`**: AI-assisted two-tab Gradio layout; custom-engineered `load_demo_model` using PEFT `add_weighted_adapter(..., combination_type="cat")` across the 4-way UI LoRA soup + `dpo_v4` so `disable_adapter()` restores Base `Qwen3.5-9B`, wired to `multicrop_ground_ui` and `verify_vqa_native_pair`.
- **`src/eval_out_of_sample.py` & `data/download_datasets.py`**: Written to verify post-tuning out-of-sample generalization on untouched benchmark splits (all of `ScreenSpot-Pro [0:396]` including the never-tuned tail `[250:396]`, and `HallusionBench (seed=42)[250:951]`) and provide reproducible Parquet staging scripts.
- **`src/plot_analysis.py` & `notebooks/error_and_ablation_analysis.ipynb`**: AI-assisted matplotlib plotting and notebook generation, manually updated and executed against all synced EPIC JSON/JSONL summaries.

All training runs, hyperparameter sweeps, ablations, negative results (`DPO v1`, `enable_thinking=True`, `DPO v2 + Zoom` interference on `HallusionBench`), and final metrics were executed and verified directly by the project team.
