"""Analyse d'erreurs + intervalles de confiance, à partir des prédictions SAUVEGARDÉES (aucune ré-inférence).

Usage (racine du dépôt) :
  python scripts/error_analysis.py --root data/raw --models resnet18_baseline efficientnet_b0_baseline

Produit :
  results/tables/by_source_{exp}_{model}.csv          métriques par source (NaN si non défini)
  results/tables/errors_{exp}_{model}_{fp|fn}.csv     faux positifs / faux négatifs (id, label, pred, score, source, condition)
  results/tables/disagreements_{exp}.csv              images où les deux modèles ne sont pas d'accord
  results/tables/confidence_intervals.csv             IC 95 % bootstrap (accuracy, ROC-AUC)
  results/error_examples/*.png                        planches d'exemples (NE PAS pousser sans vérifier les licences)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import metrics_by_group  # noqa: E402
from src.evaluation.robustness import error_tables  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["resnet18_baseline", "efficientnet_b0_baseline"])
ap.add_argument("--experiments", nargs="+", default=["standard", "ood"])
ap.add_argument("--root", default="data/raw", help="dossier des images (pour les planches)")
ap.add_argument("--results", default="results")
ap.add_argument("--top", type=int, default=50)
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--no-images", action="store_true")
a = ap.parse_args()

res = Path(a.results)
(tab := res / "tables").mkdir(parents=True, exist_ok=True)
(ex_dir := res / "error_examples").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def load(exp, model):
    p = res / "predictions" / f"{exp}_{model}_predictions.csv"
    if not p.exists():
        print(f"[absent] {p}")
        return None
    d = pd.read_csv(p)
    return d[d["pred"] != -1].copy()


def bootstrap_ci(d, n_boot):
    y, s, pr = d["label"].to_numpy(), d["score"].to_numpy(), d["pred"].to_numpy()
    acc, auc = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        acc.append((y[i] == pr[i]).mean())
        if len(np.unique(y[i])) == 2:
            auc.append(roc_auc_score(y[i], s[i]))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return q(acc), q(auc)


def grid(d, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    d = d.head(8)
    if d.empty:
        return
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), d.iterrows()):
        f = Path(a.root) / r["path"]
        if f.exists():
            ax.imshow(Image.open(f).convert("RGB"))
        ax.set_title(f"{r['source']} | label={int(r['label'])} | score={r['score']:.2f}", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


ci_rows, preds = [], {}
for exp in a.experiments:
    for model in a.models:
        d = load(exp, model)
        if d is None:
            continue
        preds[(exp, model)] = d
        metrics_by_group(d, "source").to_csv(tab / f"by_source_{exp}_{model}.csv", index=False)
        e = error_tables(d, a.top)
        e["false_positives"].to_csv(tab / f"errors_{exp}_{model}_fp.csv", index=False)
        e["false_negatives"].to_csv(tab / f"errors_{exp}_{model}_fn.csv", index=False)
        print(f"{exp:9s} {model:26s} FP={e['n_fp']:5d}  FN={e['n_fn']:5d}")
        (lo_a, hi_a), (lo_u, hi_u) = bootstrap_ci(d, a.n_boot)
        ci_rows.append({"experiment": exp, "model": model, "n": len(d),
                        "accuracy": (d["label"] == d["pred"]).mean(), "acc_ci95_low": lo_a, "acc_ci95_high": hi_a,
                        "roc_auc": roc_auc_score(d["label"], d["score"]), "auc_ci95_low": lo_u, "auc_ci95_high": hi_u})
        if not a.no_images:
            grid(e["false_negatives"], f"{exp} – {model} : faux négatifs (IA vue comme réelle)",
                 ex_dir / f"{exp}_{model}_fn.png")
            grid(e["false_positives"], f"{exp} – {model} : faux positifs (réelle vue comme IA)",
                 ex_dir / f"{exp}_{model}_fp.png")

if ci_rows:
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(tab / "confidence_intervals.csv", index=False)
    print("\nIntervalles de confiance 95 % (bootstrap) :")
    print(ci.round(4).to_string(index=False))

if len(a.models) >= 2:
    m1, m2 = a.models[:2]
    for exp in a.experiments:
        if (exp, m1) in preds and (exp, m2) in preds:
            x, y = preds[(exp, m1)], preds[(exp, m2)]
            mg = x[["path", "label", "source", "score", "pred"]].merge(
                y[["path", "score", "pred"]], on="path", suffixes=(f"_{m1}", f"_{m2}"))
            dis = mg[mg[f"pred_{m1}"] != mg[f"pred_{m2}"]]
            dis.to_csv(tab / f"disagreements_{exp}.csv", index=False)
            print(f"\n{exp} : désaccords entre modèles = {len(dis)} / {len(mg)} images")
print("\nPlanches d'exemples dans", ex_dir, "(vérifier les licences avant toute publication)")