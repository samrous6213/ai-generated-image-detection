"""Test rapide (20 images) : vérifie chemins, checkpoint et chaîne d'inférence avant un long calcul.
Usage : python scripts/smoke_test.py --root data/raw
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.generalization import load_manifest, run_inference, valid_rows
from src.evaluation.robustness import stratified_sample
from src.models.infer import load_predictor

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="data/processed/genimage_splits.csv")
ap.add_argument("--ckpt", default="models/resnet18_baseline.pth")
ap.add_argument("--root", default="data/raw")
ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()

m = load_manifest(a.manifest)
root = Path(a.root)
sample = stratified_sample(m[m.split == "val"], a.n // 2, seed=0)
missing = [p for p in sample["path"] if not (root / p).exists()]
print(f"Images introuvables : {len(missing)}/{len(sample)}")
if missing:
    print("Exemple de chemin attendu :", root / missing[0])
    sys.exit("-> mauvais --root ? (le dossier qui CONTIENT 'genimage/')")

pred = load_predictor(a.ckpt)
t = time.time()
out = valid_rows(run_inference(sample, pred, root=a.root, progress=False))
dt = time.time() - t
print(f"{len(out)} images en {dt:.1f}s -> {dt / len(out):.3f} s/image")
print(f"Estimation test_standard (6000) : {6000 * dt / len(out) / 60:.1f} min ; OOD (20000) : {20000 * dt / len(out) / 60:.1f} min")
print(out[["path", "label", "score", "pred"]].head(10).to_string(index=False))
print("(Ce test sur 20 images n'est PAS un résultat du projet.)")