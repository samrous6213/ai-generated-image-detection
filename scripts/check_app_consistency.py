"""Vérifie que le modèle utilisé par l'application donne les mêmes scores que l'évaluation.

Pour un modèle, tire quelques images du test OOD (réelles et IA bien classées, faux positifs,
faux négatifs), les passe dans le prédicteur de l'app et compare au score enregistré.
Affiche aussi les chemins à importer à la main dans l'application.

Usage :
  python scripts/check_app_consistency.py --model efficientnet_b0_baseline
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.generalization import load_frozen_settings  # noqa: E402
from src.models.infer import load_predictor  # noqa: E402


def find_predictions(model: str, split: str) -> pd.DataFrame:
    for f in sorted((ROOT / "results" / "predictions").glob("*.csv")):
        if model not in f.name or split.replace("test_", "") not in f.name:
            continue
        df = pd.read_csv(f)
        if {"path", "label", "score", "split"} <= set(df.columns):
            df = df[df["split"] == split]
            if "condition" in df.columns:
                df = df[df["condition"] == "original"]
            if len(df):
                print(f"Prédictions lues : {f.name} ({len(df)} lignes)")
                return df
    sys.exit(f"Aucun fichier de prédictions trouvé pour {model} / {split} dans results/predictions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientnet_b0_baseline")
    ap.add_argument("--split", default="test_ood")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--n", type=int, default=3, help="images par catégorie")
    a = ap.parse_args()

    ckpt = ROOT / "models" / f"{a.model}.pth"
    pred = load_predictor(str(ckpt))
    fs = load_frozen_settings(str(ckpt), pred.model_name, ROOT / "results")
    if fs:
        pred.threshold = fs["threshold"]
    print(f"Modèle : {pred.model_name} | seuil : {pred.threshold:.4f} | "
          f"empreinte SHA-256 identique au gel : {fs['checkpoint_ok'] if fs else 'gel introuvable'}")

    df = find_predictions(a.model, a.split)
    thr = pred.threshold
    df = df.assign(pred_csv=(df["score"] >= thr).astype(int))
    groups = {
        "réelle bien classée": df[(df.label == 0) & (df.pred_csv == 0)],
        "IA bien classée": df[(df.label == 1) & (df.pred_csv == 1)],
        "faux positif (réelle jugée IA)": df[(df.label == 0) & (df.pred_csv == 1)],
        "faux négatif (IA jugée réelle)": df[(df.label == 1) & (df.pred_csv == 0)],
    }
    rows, max_diff = [], 0.0
    for name, g in groups.items():
        for _, r in g.sample(min(a.n, len(g)), random_state=0).iterrows():
            p = Path(r["path"])
            p = p if p.is_absolute() and p.exists() else Path(a.root) / r["path"]
            if not p.exists():
                p = ROOT / a.root / r["path"]
            score = float(pred(Image.open(p).convert("RGB")))
            diff = abs(score - float(r["score"]))
            max_diff = max(max_diff, diff)
            rows.append({"catégorie": name, "vrai": "IA" if r["label"] == 1 else "réelle",
                         "score_eval": round(float(r["score"]), 4), "score_app": round(score, 4),
                         "écart": round(diff, 5), "fichier": str(p)})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_columns", None)
    print(out.to_string(index=False))
    print(f"\nÉcart maximal entre score de l'évaluation et score de l'app : {max_diff:.5f}")
    print("OK : mêmes scores." if max_diff < 1e-3 else
          "ATTENTION : scores différents (prétraitement, modèle ou seuil différents de l'évaluation).")


if __name__ == "__main__":
    main()