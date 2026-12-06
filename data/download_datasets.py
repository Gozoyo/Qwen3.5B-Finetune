"""Download open-source evaluation benchmarks and training datasets via Hugging Face / ModelScope.

AI Attribution: Dataset access helper written to document exact dataset identifiers and local
staging paths without committing multi-gigabyte Parquet shards to Git.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def download_via_huggingface(data_dir: Path, include_external: bool = False) -> None:
    """Download Parquet splits from Hugging Face Hub using huggingface_hub."""
    from huggingface_hub import hf_hub_download

    raw_dir = data_dir / "raw"
    train_ui_dir = data_dir / "train_ui"
    ext_dir = data_dir / "external"
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_ui_dir.mkdir(parents=True, exist_ok=True)

    core_specs = [
        ("likaixin/ScreenSpot-Pro", "data/train-00000-of-00005.parquet", train_ui_dir / "screenspot_pro_00000.parquet"),
        ("likaixin/ScreenSpot-Pro", "data/train-00001-of-00005.parquet", raw_dir / "screenspot_pro_00001.parquet"),
        ("likaixin/ScreenSpot-Pro", "data/train-00004-of-00005.parquet", raw_dir / "screenspot_pro_00004.parquet"),
        ("rayguan/HallusionBench", "data/image-00000-of-00001.parquet", raw_dir / "hallusion_image.parquet"),
        ("llamafactory/RLHF-V", "data/train-00000-of-00001.parquet", raw_dir / "rlhf_v.parquet"),
        ("MMInstruction/VLFeedback", "data/train-00000-of-00004.parquet", raw_dir / "vlfeedback_00000.parquet"),
    ]
    for repo_id, filename, dst in core_specs:
        if dst.exists():
            print(f"[skip] {dst} already exists")
            continue
        cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        dst.write_bytes(Path(cached).read_bytes())
        print(f"[saved] {dst}")

    if include_external:
        ext_dir.mkdir(parents=True, exist_ok=True)
        ext_specs = [
            ("trl-lib/rlaif-v", "data/train-00000-of-00001.parquet", ext_dir / "rlaif_v_00000.parquet"),
            ("HuggingFaceM4/ChartQA", "data/train-00000-of-00003.parquet", ext_dir / "chartqa_train_00000.parquet"),
            ("lmms-lab/NLVR2", "data/balanced_dev-00000-of-00001.parquet", ext_dir / "nlvr2_balanced_dev.parquet"),
        ]
        for repo_id, filename, dst in ext_specs:
            if dst.exists():
                continue
            cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
            dst.write_bytes(Path(cached).read_bytes())
            print(f"[saved] {dst}")
        print(
            "Additional external corpora (`ShowUI-desktop`, `ScreenSpot-v2`, `easyr1_*`, `HA-DPO`, `Visual-CoT`) "
            "can be fetched via ModelScope/HF as documented in SETUP.md."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage benchmarks and training corpora under data/.")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--include_external", action="store_true")
    args = parser.parse_args()
    download_via_huggingface(Path(args.data_dir), include_external=args.include_external)


if __name__ == "__main__":
    main()
