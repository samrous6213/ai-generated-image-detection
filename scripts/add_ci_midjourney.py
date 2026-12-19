"""Ajoute au fichier results/tables/confidence_intervals.csv les lignes (standard, ood) du modèle
Midjourney / DALL-E, par bootstrap (accuracy et ROC-AUC, intervalle à 95 %).
Les lignes des autres modèles ne sont pas modifiées. Relancer le script ne duplique rien.

Usage :  python scripts/add_ci_midjourney.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODEL = "efficientnet_b0_midjourney_dalle_corrected"
N_BOOT, SEED = 1000, 42
LABELS = ("label", "y_true", "target", "true_label")
SCORES = ("score", "prob_fake", "p_fake", "proba", "probability", "score_fake")

ci_path = ROOT / "results" / "tables" / "confidence_intervals.csv"
ci = pd.read_csv(ci_path)
thr = json.loads((ROOT / "results" / "reports" / f"protocol_freeze_{MODEL}.json").read_text())["threshold_from_validation"]
rng = np.random.default_rng(SEED)
new = []
for exp in ("standard", "ood"):
    if ((ci["experiment"] == exp) & (ci["model"] == MODEL)).any():
        print(f"{exp} : déjà présent, ignoré")
        continue
    d = pd.read_csv(ROOT / "results" / "predictions" / f"{exp}_{MODEL}_predictions.csv")
    if "condition" in d.columns:
        d = d[d["condition"] == "original"]
    lab = next((c for c in LABELS if c in d.columns), None)
    sco = next((c for c in SCORES if c in d.columns), None)
    if lab is None or sco is None:
        sys.exit(f"Colonnes non reconnues : {list(d.columns)}. Envoie-moi cette liste.")
    y, s = d[lab].to_numpy(int), d[sco].to_numpy(float)
    pred = (s >= thr).astype(int)
    n = len(y)
    acc, auc = float((pred == y).mean()), float(roc_auc_score(y, s))
    accs, aucs = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        accs.append((pred[i] == y[i]).mean())
        if len(np.unique(y[i])) == 2:
            aucs.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(accs, [2.5, 97.5])
    alo, ahi = np.percentile(aucs, [2.5, 97.5])
    print(f"{exp} : n={n} accuracy={acc:.4f} [{lo:.4f}, {hi:.4f}]  AUC={auc:.4f} [{alo:.4f}, {ahi:.4f}]")
    new.append(dict(experiment=exp, model=MODEL, n=n, accuracy=acc, acc_ci95_low=lo, acc_ci95_high=hi,
                    roc_auc=auc, auc_ci95_low=alo, auc_ci95_high=ahi))
if new:
    out = pd.concat([ci, pd.DataFrame(new)[ci.columns]], ignore_index=True)
    out.to_csv(ci_path, index=False)
    print("Écrit :", ci_path)
