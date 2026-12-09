"""Tests de robustesse (Membre C).

Les transformations sont appliquées en mémoire sur des COPIES (les originaux ne sont jamais
modifiés), identiquement aux deux classes, puis passées à predict_fn (prétraitement de B,
séparé de ces transformations). Le modèle n'est pas ré-entraîné.

Note méthodologique : toutes les images sont ré-encodées de la même façon
(même la condition « originale » reste telle quelle, sans ré-encodage), ce qui est
documenté dans le tableau de paramètres.
"""
from __future__ import annotations

import io
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from .generalization import run_inference, valid_rows
from .metrics import compute_metrics, plot_roc


# ------------------------------------------------------------- Transformations
def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def resize_to(img: Image.Image, size: int) -> Image.Image:
    """Redimensionne en size×size (interpolation bicubique). Le prétraitement de B
    ré-agrandira ensuite l'image à la taille d'entrée du modèle : on mesure donc la perte de détails."""
    return img.convert("RGB").resize((int(size), int(size)), Image.BICUBIC)


def gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=float(radius)))


def gaussian_noise(img: Image.Image, sigma: float, seed: int = 0) -> Image.Image:
    """Bruit gaussien (sigma en niveaux de gris 0-255), graine fixe -> reproductible."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    arr = np.clip(arr + rng.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# (nom, paramètre affiché, fonction) — modifiable ; paramètres du sujet : JPEG 90/70/50, resize 224/128/64
DEFAULT_CONDITIONS = [
    ("Originale", "Aucun", None),
    ("JPEG", "Qualité 90", partial(jpeg_compress, quality=90)),
    ("JPEG", "Qualité 70", partial(jpeg_compress, quality=70)),
    ("JPEG", "Qualité 50", partial(jpeg_compress, quality=50)),
    ("Resize", "224 px", partial(resize_to, size=224)),
    ("Resize", "128 px", partial(resize_to, size=128)),
    ("Resize", "64 px", partial(resize_to, size=64)),
    ("Flou", "rayon 1", partial(gaussian_blur, radius=1)),
    ("Bruit", "sigma 5", partial(gaussian_noise, sigma=5)),
]


def stratified_sample(df: pd.DataFrame, n_per_class: int, seed: int = 0) -> pd.DataFrame:
    """n images par classe (0=real, 1=fake), tirage reproductible. Compatible pandas 2 et 3."""
    parts = [df[df["label"] == lab].sample(min(int((df["label"] == lab).sum()), n_per_class), random_state=seed)
             for lab in (0, 1)]
    return pd.concat(parts)


def run_robustness(manifest: pd.DataFrame, split: str, predict_fn, threshold: float,
                   model_name: str, conditions=DEFAULT_CONDITIONS, root: str | Path = ".",
                   results_dir: str | Path = "results", max_images: int | None = None,
                   seed: int = 0) -> pd.DataFrame:
    """Évalue le modèle figé sur chaque condition. Retourne le tableau de résultats (réellement mesurés)."""
    results_dir = Path(results_dir)
    df = manifest[manifest["split"] == split]
    if max_images and len(df) > max_images:  # sous-échantillon stratifié et reproductible
        df = stratified_sample(df, max_images // 2, seed)
    rows, preds, curves = [], [], {}
    for name, param, fn in conditions:
        cond = f"{name} | {param}"
        pr = run_inference(df, predict_fn, fn, root, cond, threshold, progress=False)
        ok = valid_rows(pr)
        m = compute_metrics(ok["label"], ok["pred"], ok["score"])
        rows.append({"Transformation": name, "Paramètre": param, "n": m["n"],
                     "Accuracy": m["accuracy"], "F1": m["f1"], "ROC-AUC": m["roc_auc"],
                     "Recall (fake)": m["recall"], "FPR (real→fake)": m["fp"] / max(m["fp"] + m["tn"], 1)})
        preds.append(pr)
        if name in ("Originale", "JPEG"):
            curves[cond] = (ok["label"], ok["score"])
    table = pd.DataFrame(rows)
    base = table.iloc[0]
    table["Δ Accuracy"] = table["Accuracy"] - base["Accuracy"]
    table["Δ ROC-AUC"] = table["ROC-AUC"] - base["ROC-AUC"]
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "tables" / f"robustness_{model_name}.csv", index=False)
    all_pred = pd.concat(preds)
    (results_dir / "predictions").mkdir(parents=True, exist_ok=True)
    all_pred.to_csv(results_dir / "predictions" / f"robustness_{model_name}_predictions.csv", index=False)
    plot_robustness(table, results_dir / "figures" / f"robustness_{model_name}.png", model_name)
    if curves:
        plot_roc(curves, results_dir / "figures" / f"roc_robustness_{model_name}.png", "ROC – robustesse")
    return table


def plot_robustness(table: pd.DataFrame, path: str | Path, title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = (table["Transformation"] + "\n" + table["Paramètre"]).tolist()
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(max(7, len(table) * 0.9), 4))
    w = 0.38
    ax.bar(x - w / 2, table["Accuracy"], w, label="Accuracy")
    ax.bar(x + w / 2, table["ROC-AUC"], w, label="ROC-AUC")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Robustesse – {title}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------ Analyse d'erreurs
def error_tables(pred_df: pd.DataFrame, top_k: int = 20) -> dict[str, pd.DataFrame]:
    """Faux positifs / faux négatifs avec identifiant, label, prédiction, score, source, condition."""
    ok = valid_rows(pred_df)
    cols = ["image_id", "label", "pred", "score", "source", "condition", "path"]
    fp = ok[(ok["label"] == 0) & (ok["pred"] == 1)].sort_values("score", ascending=False)
    fn = ok[(ok["label"] == 1) & (ok["pred"] == 0)].sort_values("score")
    return {"false_positives": fp[cols].head(top_k), "false_negatives": fn[cols].head(top_k),
            "n_fp": len(fp), "n_fn": len(fn)}


def model_disagreements(pred_a: pd.DataFrame, pred_b: pd.DataFrame,
                        name_a: str = "A", name_b: str = "B") -> pd.DataFrame:
    """Images où deux modèles ne sont pas d'accord (même image_id)."""
    m = pred_a[["image_id", "label", "source", "score", "pred"]].merge(
        pred_b[["image_id", "score", "pred"]], on="image_id", suffixes=(f"_{name_a}", f"_{name_b}"))
    return m[m[f"pred_{name_a}"] != m[f"pred_{name_b}"]]