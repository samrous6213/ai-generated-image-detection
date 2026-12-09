"""CLI reproductible du Membre C.

Exemples (depuis la racine du dépôt) :
  python -m src.evaluation.run_eval val-threshold --manifest data/processed/manifest.csv --ckpt models/best_model.pt
  python -m src.evaluation.run_eval standard      --manifest data/processed/manifest.csv --ckpt models/best_model.pt --threshold 0.47
  python -m src.evaluation.run_eval freeze        --manifest ... --ckpt ... --threshold 0.47 --ood-sources genC
  python -m src.evaluation.run_eval ood           --manifest ... --ckpt ...
  python -m src.evaluation.run_eval robustness    --manifest ... --ckpt ... --threshold 0.47
"""
import argparse
from pathlib import Path

from .generalization import (compare_standard_ood, evaluate_ood, evaluate_split, freeze_protocol,
                             load_manifest, run_inference, valid_rows)
from .metrics import choose_threshold_on_validation
from .robustness import run_robustness



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val-threshold", "standard", "freeze", "ood", "robustness"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=".", help="dossier auquel les chemins du manifeste sont relatifs")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--ood-sources", nargs="*", default=[])
    ap.add_argument("--results", default="results")
    ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()

    from src.models.infer import load_predictor
    predictor = load_predictor(a.ckpt)
    manifest = load_manifest(a.manifest)
    name = predictor.model_name

    if a.cmd == "val-threshold":  # seuil choisi sur VALIDATION uniquement
        pred = valid_rows(run_inference(manifest[manifest.split == "val"], predictor, root=a.root))
        t = choose_threshold_on_validation(pred["label"], pred["score"], "youden")
        print(f"Seuil (validation, Youden) = {t:.4f}  -> à passer via --threshold")
    elif a.cmd == "standard":
        t = a.threshold if a.threshold is not None else predictor.threshold
        r = evaluate_split(manifest, "test_standard", predictor, t, name, "standard", a.root, a.results)
        print(r["metrics"])
    elif a.cmd == "freeze":
        t = a.threshold if a.threshold is not None else predictor.threshold
        print(freeze_protocol(a.ckpt, t, a.manifest, a.ood_sources, "voir src/models/infer.py",
                              Path(a.results) / "reports" / f"protocol_freeze_{name}.json", name))
    elif a.cmd == "ood":
        r = evaluate_ood(manifest, predictor, Path(a.results) / "reports" / f"protocol_freeze_{name}.json", a.root, a.results)
        print(r["metrics"])
        print(compare_standard_ood(a.results))
    elif a.cmd == "robustness":
        t = a.threshold if a.threshold is not None else predictor.threshold
        print(run_robustness(manifest, "test_standard", predictor, t, name, root=a.root,
                             results_dir=a.results, max_images=a.max_images))


if __name__ == "__main__":
    main()