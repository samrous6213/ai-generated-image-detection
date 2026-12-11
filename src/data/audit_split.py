"""
Script d'audit indépendant du split.

Vérifie les invariants suivants :
1. Aucun original_id n'apparaît dans deux splits (pas de fuite).
2. Aucun générateur OOD (glide) dans train/val.
3. Équilibre des classes par split (ratio ~50/50, tolérance 0.4–0.6).
4. Cohérence des chemins : chaque filepath existe sur disque.
5. Aucune image transformée dans train/val (les transforms sont réservées
   au test de robustesse).

Usage :
    python src/data/audit_split.py
"""

from pathlib import Path
import sys

import pandas as pd

SPLITS_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/cifake_splits.csv")
# Le préfixe des chemins dépend du dataset :
# - GenImage : chemins relatifs à data/raw/ (ex. "genimage/sd_v14/fake/...")
# - CIFAKE   : chemins relatifs à data/raw/cifake/ (ex. "train/REAL/...")
if len(sys.argv) > 2:
    RAW_ROOT = Path(sys.argv[2])
elif "cifake" in str(SPLITS_PATH).lower():
    RAW_ROOT = Path("data/raw/cifake")
else:
    RAW_ROOT = Path("data/raw")

OOD_GENERATOR = "glide"
CLASS_RATIO_MIN = 0.4
CLASS_RATIO_MAX = 0.6


def load_splits(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"splits.csv introuvable : {path}. Lance d'abord src/data/split.py."
        )
    return pd.read_csv(path)


def audit(df: pd.DataFrame) -> list[str]:
    errors: list[str] = []

    # 1. Fuite d'original_id entre splits
    id_splits = df.groupby("original_id")["split"].nunique()
    leaks = id_splits[id_splits > 1]
    if len(leaks) > 0:
        errors.append(
            f"{len(leaks)} original_id apparaissent dans plusieurs splits "
            f"(ex. : {list(leaks.index[:5])})."
        )

    # 2. Générateur OOD dans train/val
    if "test_ood" in df["split"].values:
        c_in_train = df[
            (df["source"] == OOD_GENERATOR)
            & (df["split"].isin(["train", "val"]))
        ]
        if len(c_in_train) > 0:
            errors.append(
                f"Générateur OOD '{OOD_GENERATOR}' trouvé dans train/val : "
                f"{len(c_in_train)} images."
            )

    # 3. Équilibre des classes par split
    for split_name in sorted(df["split"].unique()):
        sub = df[df["split"] == split_name]
        ratio = sub["label"].mean()
        if not (CLASS_RATIO_MIN <= ratio <= CLASS_RATIO_MAX):
            errors.append(
                f"Split '{split_name}' déséquilibré : ratio label=1 -> {ratio:.2f} "
                f"(attendu {CLASS_RATIO_MIN}–{CLASS_RATIO_MAX})."
            )

    # 4. Cohérence des chemins
    missing_paths = []
    for fp in df["filepath"]:
        if not (RAW_ROOT / fp).exists():
            missing_paths.append(fp)
    if missing_paths:
        errors.append(
            f"{len(missing_paths)} filepaths introuvables sur disque "
            f"(ex. : {missing_paths[:3]})."
        )

    # 5. Aucune transform dans train/val
    if "transform" in df.columns:
        transformed_in_train = df[
            (df["transform"] != "none")
            & (df["split"].isin(["train", "val"]))
        ]
        if len(transformed_in_train) > 0:
            errors.append(
                f"{len(transformed_in_train)} images transformées présentes "
                "dans train/val (les transforms sont réservées au test de robustesse)."
            )

    return errors


def main() -> None:
    print(f"Chargement de {SPLITS_PATH}...")
    df = load_splits(SPLITS_PATH)
    print(f"  -> {len(df)} lignes.\n")

    print("Répartition par split :")
    print(df["split"].value_counts().to_string())
    print()

    print("Répartition par (split, label) :")
    print(df.groupby(["split", "label"]).size().to_string())
    print()

    errors = audit(df)

    if errors:
        print("❌ ERREURS DÉTECTÉES :")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)
    else:
        print("✅ Aucune erreur détectée. Split valide.")


if __name__ == "__main__":
    main()