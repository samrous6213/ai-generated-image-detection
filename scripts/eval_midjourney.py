"""Évaluation exploratoire du modèle Midjourney / DALL-E sur SON test (même jeu que l'entraînement).

  python scripts/eval_midjourney.py
  python scripts/eval_midjourney.py --ckpt models/efficientnet_b0_midjourney_dalle_corrected.pth

Sorties :
  results/tables/midjourney_dalle_metrics.csv                 (une ligne par seuil : 0,5 et seuil du JSON)
  results/predictions/midjourney_dalle_test_predictions.csv   (score de chaque image)

ATTENTION : le test sert déjà à choisir le meilleur checkpoint et le seuil (train_midjourney_dalle.py) :
ces chiffres sont optimistes et ne mesurent PAS la généralisation à un générateur inconnu.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.midjourney_dalle import create_midjourney_dataset  # noqa: E402
from src.models.infer import load_predictor  # noqa: E402


def confusion(y, p):
    tn = int(((y == 0) & (p == 0)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tp = int(((y == 1) & (p == 1)).sum())
    return tn, fp, fn, tp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/efficientnet_b0_midjourney_dalle_corrected.pth")
    ap.add_argument("--images", default="data/raw/midjourney_dalle_sd/images/test")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    ckpt = ROOT / a.ckpt
    pred = load_predictor(str(ckpt))
    meta = ckpt.with_name(f"{ckpt.stem}_threshold.json")
    thr_json = json.loads(meta.read_text(encoding="utf-8"))["threshold"] if meta.is_file() else None

    ds = create_midjourney_dataset(ROOT / a.images)
    print(f"Classes : {ds.class_to_idx} | {len(ds)} images")  # attendu : {'real': 0, 'fake': 1}
    rows = []
    for i, (path, y) in enumerate(ds.samples):
        rows.append({"path": path, "label": y, "score": float(pred(Image.open(path).convert("RGB")))})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ds)}")
    df = pd.DataFrame(rows)
    (ROOT / "results" / "predictions").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "predictions" / "midjourney_dalle_test_predictions.csv", index=False)

    y, s = df["label"].to_numpy(), df["score"].to_numpy()
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(42)
    out = []
    for thr in [0.5] + ([thr_json] if thr_json is not None and abs(thr_json - 0.5) > 1e-9 else []):
        p = (s >= thr).astype(int)
        tn, fp, fn, tp = confusion(y, p)
        acc = (tn + tp) / len(y)
        boots = []
        for _ in range(a.boot):
            idx = rng.integers(0, len(y), len(y))
            boots.append((p[idx] == y[idx]).mean())
        prec = tp / (tp + fp) if tp + fp else float("nan"); rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
        out.append({"seuil": round(float(thr), 4), "n": len(y), "accuracy": acc,
                    "acc_ci95_low": float(np.percentile(boots, 2.5)), "acc_ci95_high": float(np.percentile(boots, 97.5)),
                    "precision": prec, "recall": rec, "f1": f1, "roc_auc": auc, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                    "note": "exploratoire : test utilisé pour le checkpoint et le seuil"})
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "results" / "tables" / "midjourney_dalle_metrics.csv", index=False)
    print(res.drop(columns="note").to_string(index=False))


if __name__ == "__main__":
    main()