"""Score une image avec chaque modèle de models/*.pth (même chemin de code que l'app).

Usage :
  python scripts/score_image.py chemin/vers/image.jpg
"""
import hashlib
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.generalization import load_frozen_settings  # noqa: E402
from src.models.infer import load_predictor  # noqa: E402


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage : python scripts/score_image.py chemin/vers/image.jpg")
    img_path = Path(sys.argv[1])
    img = Image.open(img_path)
    print(f"Image : {img_path.name} | format {img.format} | mode {img.mode} | taille {img.size}")
    img = img.convert("RGB")
    for ckpt in sorted((ROOT / "models").glob("*.pth")):
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:12]
        pred = load_predictor(str(ckpt))
        fs = load_frozen_settings(str(ckpt), pred.model_name, ROOT / "results")
        thr = fs["threshold"] if fs else pred.threshold
        score = float(pred(img))
        verdict = "IA" if score >= thr else "réelle"
        print(f"{ckpt.name:34s} sha256={sha}  score_IA={score:.8f}  seuil={thr:.4f}  -> {verdict}")


if __name__ == "__main__":
    main()