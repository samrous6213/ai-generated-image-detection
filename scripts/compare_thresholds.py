"""Compare deux seuils (validation uniquement) : TPR, FPR et J de Youden pour chacun.

Usage :
  python scripts/compare_thresholds.py --model resnet18_baseline --t1 0.4283 --t2 0.4390
  python scripts/compare_thresholds.py --model efficientnet_b0_baseline --t1 0.4024 --t2 0.5499
Ne lit jamais les splits de test.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.generalization import load_manifest, run_inference, valid_rows  # noqa: E402
from src.models.infer import load_predictor  # noqa: E402


def rates(y, s, t):
    p = s >= t
    tpr = float(p[y == 1].mean())
    fpr = float(p[y == 0].mean())
    return tpr, fpr, tpr - fpr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--t1", type=float, required=True, help="premier seuil (ex. le nôtre)")
    ap.add_argument("--t2", type=float, required=True, help="second seuil (ex. celui de Sara)")
    ap.add_argument("--manifest", default="data/processed/genimage_splits.csv")
    ap.add_argument("--root", default="data/raw")
    a = ap.parse_args()

    pred = load_predictor(str(ROOT / "models" / f"{a.model}.pth"))
    man = load_manifest(a.manifest)
    df = valid_rows(run_inference(man[man.split == "val"], pred, root=a.root))  # VALIDATION seulement
    y, s = df["label"].to_numpy(), df["score"].to_numpy(dtype=float)
    lo, hi = sorted((a.t1, a.t2))
    print(f"\n{a.model} : {len(df)} images de validation ({int((y == 1).sum())} IA, {int((y == 0).sum())} réelles)")
    for name, t in (("t1", a.t1), ("t2", a.t2)):
        tpr, fpr, j = rates(y, s, t)
        print(f"  {name} = {t:.4f} : TPR = {tpr:.4f}  FPR = {fpr:.4f}  J = {j:.4f}")
    n_between = int(((s >= lo) & (s < hi)).sum())
    print(f"  images de validation dont le score est entre {lo:.4f} et {hi:.4f} : {n_between}")


if __name__ == "__main__":
    main()