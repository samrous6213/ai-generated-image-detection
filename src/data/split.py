"""
Script de génération du split train/val/test pour CIFAKE.

CIFAKE ne contient qu'un seul générateur (Stable Diffusion v1.4), donc le test
OOD (hors distribution) est impossible sur ce dataset. Ce script produit
uniquement un split train/val/test_std stratifié par classe, pour valider le
pipeline avant de passer à GenImage.

Le split OOD sera ajouté plus tard dans un script dédié (genimage_split.py).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROCESSED_DIR = Path("data/processed")
METADATA_PATH = PROCESSED_DIR / "cifake_metadata.csv"
SPLITS_PATH = PROCESSED_DIR / "cifake_splits.csv"

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def load_metadata(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"metadata.csv introuvable : {path}. "
            "Lance d'abord le notebook 01_dataset_exploration.ipynb."
        )
    df = pd.read_csv(path)
    required = {"filepath", "label", "source", "original_id", "transform"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans metadata.csv : {missing}")
    return df


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Split stratifié par label : train / val / test_std."""
    # 1. train vs (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=df["label"],
        random_state=RANDOM_SEED,
    )
    # 2. val vs test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        stratify=temp_df["label"],
        random_state=RANDOM_SEED,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test_std"

    return pd.concat([train_df, val_df, test_df], ignore_index=True)


# ---------------------------------------------------------------------------
# Vérifications
# ---------------------------------------------------------------------------
def check_invariants(splits_df: pd.DataFrame) -> None:
    """Vérifie les invariants de base avant sauvegarde."""
    # Aucun original_id dans deux splits
    id_splits = splits_df.groupby("original_id")["split"].nunique()
    n_leaks = int((id_splits > 1).sum())
    if n_leaks > 0:
        raise ValueError(
            f"{n_leaks} original_id présents dans plusieurs splits (fuite de données)."
        )

    # Équilibre des classes par split
    for split_name in splits_df["split"].unique():
        sub = splits_df[splits_df["split"] == split_name]
        ratio = sub["label"].mean()
        if not (0.4 <= ratio <= 0.6):
            raise ValueError(
                f"Split '{split_name}' déséquilibré : ratio label=1 -> {ratio:.2f} "
                "(attendu entre 0.4 et 0.6)."
            )

    # Aucun générateur OOD (glide) dans train/val
    if "test_ood" in splits_df["split"].values:
        c_in_train = splits_df[
            (splits_df["source"] == "glide")
            & (splits_df["split"].isin(["train", "val"]))
        ]
        if len(c_in_train) > 0:
            raise ValueError(
                f"Générateur C (glide) trouvé dans train/val : {len(c_in_train)} images."
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("Chargement de metadata.csv...")
    df = load_metadata(METADATA_PATH)
    print(f"  -> {len(df)} images chargées.")

    print("Génération du split...")
    splits_df = make_splits(df)

    print("Vérification des invariants...")
    check_invariants(splits_df)

    # Réordonner les colonnes pour lisibilité
    cols = [
        "filepath",
        "label",
        "source",
        "split",
        "resolution",
        "format",
        "original_id",
        "transform",
    ]
    cols = [c for c in cols if c in splits_df.columns]
    splits_df = splits_df[cols]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    splits_df.to_csv(SPLITS_PATH, index=False)
    print(f"splits.csv sauvegardé : {SPLITS_PATH}")

    print("\nRépartition par split :")
    print(splits_df["split"].value_counts().to_string())

    print("\nRépartition par (split, label) :")
    print(splits_df.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()