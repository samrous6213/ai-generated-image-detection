"""
Script de génération du split train/val/test_std/test_ood pour GenImage.

Structure attendue :
    data/processed/genimage_metadata.csv
        colonnes : filepath, label, source, split, resolution, format,
                   original_id, transform

Sources :
    - real  : images réelles (distinctes entre générateurs)
    - sd14  : Stable Diffusion v1.4 (générateur A, entraînement)
    - biggan: BigGAN (générateur B, entraînement)
    - glide : GLIDE (générateur C, test OOD)

Règle de split :
    - train/val/test_std : real (sd_v14 + biggan) + sd14 + biggan
    - test_ood           : real (glide) + glide
    - Aucun glide dans train/val/test_std.
    - Aucun original_id dans deux splits.
    - Ratio label ~50/50 dans chaque split.

Usage :
    python src/data/genimage_split.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROCESSED_DIR = Path("data/processed")
METADATA_PATH = PROCESSED_DIR / "genimage_metadata.csv"
SPLITS_PATH = PROCESSED_DIR / "genimage_splits.csv"

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

OOD_SOURCE = "glide"
KNOWN_SOURCES = {"real", "sd14", "biggan"}


def load_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lance d'abord le notebook "
            "02_genimage_exploration.ipynb."
        )
    df = pd.read_csv(path)
    required = {"filepath", "label", "source", "original_id", "transform"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans metadata : {missing}")
    return df


def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Séparer known (real+sd14+biggan) et ood (real_glide+glide)
    #    On identifie les real de glide via le filepath
    is_glide_real = df["filepath"].str.contains("genimage/glide/real")
    is_glide_fake = df["source"] == "glide"
    is_ood = is_glide_real | is_glide_fake

    ood_df = df[is_ood].copy()
    known_df = df[~is_ood].copy()

    print(f"Known (train/val/test_std) : {len(known_df)} images")
    print(f"OOD (test_ood)             : {len(ood_df)} images")

    # 2. Split stratifié de known
    train_df, temp_df = train_test_split(
        known_df,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=known_df["label"],
        random_state=RANDOM_SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=RANDOM_SEED,
    )

    train_df = train_df.copy(); train_df["split"] = "train"
    val_df = val_df.copy();     val_df["split"] = "val"
    test_df = test_df.copy();   test_df["split"] = "test_std"
    ood_df = ood_df.copy();     ood_df["split"] = "test_ood"

    return pd.concat([train_df, val_df, test_df, ood_df], ignore_index=True)


def check_invariants(splits_df: pd.DataFrame) -> None:
    # 1. Aucun original_id dans deux splits
    id_splits = splits_df.groupby("original_id")["split"].nunique()
    n_leaks = int((id_splits > 1).sum())
    if n_leaks > 0:
        raise ValueError(f"{n_leaks} original_id dans plusieurs splits (fuite).")

    # 2. Aucun glide dans train/val/test_std
    forbidden = splits_df[
        (splits_df["source"] == OOD_SOURCE)
        & (splits_df["split"].isin(["train", "val", "test_std"]))
    ]
    if len(forbidden) > 0:
        raise ValueError(
            f"Générateur '{OOD_SOURCE}' trouvé dans train/val/test_std : "
            f"{len(forbidden)} images."
        )

    # 3. Équilibre des classes par split
    for split_name in splits_df["split"].unique():
        sub = splits_df[splits_df["split"] == split_name]
        ratio = sub["label"].mean()
        if not (0.4 <= ratio <= 0.6):
            raise ValueError(
                f"Split '{split_name}' déséquilibré : ratio label=1 → {ratio:.2f}"
            )


def main() -> None:
    print("Chargement de genimage_metadata.csv...")
    df = load_metadata(METADATA_PATH)
    print(f"  → {len(df)} images chargées.")

    print("Génération du split...")
    splits_df = make_splits(df)

    print("Vérification des invariants...")
    check_invariants(splits_df)

    cols = ["filepath", "label", "source", "split", "resolution",
            "format", "original_id", "transform"]
    cols = [c for c in cols if c in splits_df.columns]
    splits_df = splits_df[cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(SPLITS_PATH, index=False)
    print(f"\ngenimage_splits.csv sauvegardé : {SPLITS_PATH}")

    print("\nRépartition par split :")
    print(splits_df["split"].value_counts().to_string())

    print("\nRépartition par (split, source) :")
    print(splits_df.groupby(["split", "source"]).size().to_string())

    print("\nRépartition par (split, label) :")
    print(splits_df.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()

