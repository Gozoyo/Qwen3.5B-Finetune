# Datasets & Access Instructions

Raw Parquet datasets exceed GitHub's 100 MB file limit and are excluded via `.gitignore`.
Run [download_datasets.py](download_datasets.py) to fetch the evaluation benchmarks and open-source training datasets locally.

## Benchmarks (Strict Zero Training Overlap)
- **ScreenSpot-Pro** (`likaixin/ScreenSpot-Pro`): `396` test rows across `screenspot_pro_00001.parquet` (`premiere`, `quartus`, `solidworks`, `stata`) and `screenspot_pro_00004.parquet` (`blender`, `davinci`, `photoshop`, `powerpoint`).
- **HallusionBench** (`rayguan/HallusionBench`): `951` image VQA rows (`hallusion_image.parquet`, evaluated deterministically with `shuffle(seed=42)`).

## Training & Preference Alignment Corpora
- **UI Grounding SFT (`UI-SFT v1 / Pro / v2`)**: `screenspot_pro_00000.parquet`, `ShowUI-desktop`, `ScreenSpot-v2`, `EasyR1-GUI` (`easyr1_10k_hard`, `easyr1_uground_4k9`, `easyr1_waveui_4k9`), all filtered with `BANNED_KEYWORDS` against all 8 test applications.
- **VQA Evidence & DPO (`DPO v2 / v3 / v4`, `VQA-Zoom-SFT`)**: `RLHF-V`, `VLFeedback`, `HA-DPO`, `Visual-CoT-27k-SFT-Sharegpt`, `RLAIF-V`, `ChartQA`, `NLVR2`.
