"""Test « terrain » exploratoire : score deux dossiers d'images (IA et réelles) avec un modèle gelé.

  python scripts/score_folder.py --ia terrain/ia --reel terrain/reel --model efficientnet_b0_baseline

Sorties : results/tables/field_test_<modèle>.csv (une ligne par image) + résumé affiché.
ATTENTION : petit échantillon non contrôlé (sources, compression, taille inconnues) -> résultat exploratoire,
sans intervalle de confiance ; ne remplace pas l'évaluation du protocole. Le seuil est celui du gel (jamais modifié).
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

EXT = {".jpg", ".jpeg", ".png", ".webp"}


def collect(folder, label):
    rows = []
    for f in sorted(Path(folder).rglob("*")):
        if f.suffix.lower() in EXT:
            rows.append((f, label))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ia", required=True)
    ap.add_argument("--reel", required=True)
    ap.add_argument("--model", default="efficientnet_b0_baseline")
    a = ap.parse_args()

    ckpt = ROOT / "models" / f"{a.model}.pth"
    pred = load_predictor(str(ckpt))
    fs = load_frozen_settings(str(ckpt), pred.model_name, ROOT / "results")
    thr = fs["threshold"] if fs else pred.threshold
    print(f"Modèle {pred.model_name} | seuil {thr:.4f} | empreinte conforme au gel : {fs['checkpoint_ok'] if fs else 'gel introuvable'}")

    items = collect(a.ia, 1) + collect(a.reel, 0)
    if not items:
        sys.exit("Aucune image trouvée (jpg, jpeg, png, webp).")
    rows = []
    for f, y in items:
        try:
            im = Image.open(f); fmt = im.format; size = im.size
            s = float(pred(im.convert("RGB")))
        except Exception as e:
            print(f"ignorée : {f.name} ({type(e).__name__})"); continue
        rows.append({"fichier": f.name, "vrai": "IA" if y else "réelle", "format": fmt, "largeur": size[0], "hauteur": size[1],
                     "ko": round(f.stat().st_size / 1024, 1), "score_IA": round(s, 6), "décision": "IA" if s >= thr else "réelle"})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "tables" / f"field_test_{pred.model_name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    ia, re_ = df[df.vrai == "IA"], df[df.vrai == "réelle"]
    print(f"\nImages IA : {len(ia)} | détectées comme IA : {(ia.décision == 'IA').sum()} ({100 * (ia.décision == 'IA').mean():.0f} %)")
    for fmt, g in ia.groupby("format"):
        print(f"   {fmt:5s}: {(g.décision == 'IA').sum()}/{len(g)} détectées")
    print(f"Images réelles : {len(re_)} | accusées à tort : {(re_.décision == 'IA').sum()} ({100 * (re_.décision == 'IA').mean():.0f} %)" if len(re_) else "")
    print(f"\nDétail : {out}")


if __name__ == "__main__":
    main()