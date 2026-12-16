from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARQUET_ROOT = PROJECT_ROOT / "data" / "raw" / "midjourney_dalle_sd" / "data"
IMAGE_ROOT = PROJECT_ROOT / "data" / "raw" / "midjourney_dalle_sd" / "images"
PARQUET_FILES = {
    "train": [
        "train-00000-of-00003.parquet",
        "train-00001-of-00003.parquet",
        "train-00002-of-00003.parquet",
    ],
    "test": ["test-00000-of-00001.parquet"],
}
LABEL_NAMES = {0: "real", 1: "fake"}


def extract_parquet(parquet_path: Path, split: str, counts: dict[str, int]) -> None:
    parquet = pq.ParquetFile(parquet_path)
    for batch in parquet.iter_batches(columns=["image", "label"], batch_size=128):
        for row in batch.to_pylist():
            label = 1 - row["label"]
            if label not in LABEL_NAMES:
                raise ValueError(
                    f"Unexpected label {label!r} in {parquet_path.name}; expected 0 or 1"
                )

            image_data = (row["image"] or {}).get("bytes")
            if not image_data:
                raise ValueError(
                    f"Missing image bytes in {parquet_path.name}, "
                    f"row {sum(counts.values()) + 1}"
                )

            label_name = LABEL_NAMES[label]
            output_dir = IMAGE_ROOT / split / label_name
            output_dir.mkdir(parents=True, exist_ok=True)
            counts[label_name] += 1
            output_path = output_dir / f"{split}_{label_name}_{counts[label_name]:06d}.jpg"

            try:
                with Image.open(BytesIO(image_data)) as image:
                    image.convert("RGB").save(output_path, format="JPEG", quality=95)
            except Exception as exc:
                raise ValueError(
                    f"Could not decode image in {parquet_path.name} "
                    f"(label {label}, index {counts[label_name]})"
                ) from exc


def main() -> None:
    counts_by_split = {
        split: {label_name: 0 for label_name in LABEL_NAMES.values()}
        for split in PARQUET_FILES
    }

    for split, filenames in PARQUET_FILES.items():
        for filename in filenames:
            parquet_path = PARQUET_ROOT / filename
            if not parquet_path.is_file():
                raise FileNotFoundError(f"Parquet file not found: {parquet_path}")
            extract_parquet(parquet_path, split, counts_by_split[split])

    for split, counts in counts_by_split.items():
        for label_name, count in counts.items():
            print(f"{IMAGE_ROOT / split / label_name}: {count} images extracted")


if __name__ == "__main__":
    main()
