"""Évaluation standard et hors distribution (OOD) (Membre C).

Contrat avec les autres membres
--------------------------------
Manifeste (Membre A), CSV avec au minimum les colonnes :
    image_id, path, label (0=real, 1=fake), source (ex. "real_imagenet", "genA"), split
    split ∈ {train, val, test_standard, test_ood}

Inférence (Membre B) : une fonction  predict_fn(PIL.Image) -> float  renvoyant la
probabilité estimée d'être FAKE (classe 1), prétraitement exact de B inclus.
Optionnel : predict_fn.batch(list[PIL.Image]) -> list[float] pour aller plus vite.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from PIL import Image

from .metrics import (
    append_metrics_row, compute_metrics, metrics_by_group, plot_confusion_matrix,
    plot_roc, save_predictions, scores_to_preds,
)

REQUIRED_COLS = ["image_id", "path", "label", "source", "split"]


# ------------------------------------------------------------------ Utilitaires
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Charge le manifeste de A. Accepte son format réel (filepath, label, source, split, original_id)
    en le renommant vers les colonnes attendues (path, image_id)."""
    df = pd.read_csv(path)
    df = df.rename(columns={"filepath": "path"})
    df["split"] = df["split"].replace({"test_std": "test_standard", "validation": "val"})
    if "image_id" not in df.columns:
        df["image_id"] = df["original_id"] if "original_id" in df.columns else df["path"]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le manifeste : {missing}")
    print("Splits trouvés :", sorted(df["split"].unique()))
    return df


def check_no_leakage(manifest: pd.DataFrame, ood_sources: Iterable[str]) -> None:
    """Le(s) générateur(s) OOD ne doivent apparaître ni en train ni en validation,
    et aucun image_id ne doit être partagé entre splits."""
    ood_sources = set(ood_sources)
    bad = manifest[manifest["split"].isin(["train", "val"]) & manifest["source"].isin(ood_sources)]
    if len(bad):
        raise RuntimeError(f"FUITE : sources OOD {ood_sources} présentes en train/val ({len(bad)} images).")
    dup = manifest.groupby("image_id")["split"].nunique()
    if (dup > 1).any():
        raise RuntimeError(f"FUITE : {int((dup > 1).sum())} image_id présents dans plusieurs splits.")


def run_inference(df: pd.DataFrame, predict_fn: Callable, transform: Callable | None = None,
                  root: str | Path = ".", condition: str = "original",
                  threshold: float = 0.5, progress: bool = True) -> pd.DataFrame:
    """Applique (optionnellement) `transform` puis `predict_fn` à chaque image du DataFrame.

    Retourne un DataFrame de prédictions (colonnes standard de metrics.PRED_COLUMNS).
    Les images illisibles sont consignées (score NaN) et ignorées dans les métriques.
    """
    root = Path(root)
    scores, errors = [], []
    it = df.itertuples(index=False)
    try:
        from tqdm import tqdm  # optionnel
        if progress:
            it = tqdm(it, total=len(df), desc=condition)
    except ImportError:
        pass
    for row in it:
        try:
            img = Image.open(root / row.path).convert("RGB")
            if transform is not None:
                img = transform(img)
            scores.append(float(predict_fn(img)))
            errors.append("")
        except Exception as e:  # image corrompue, etc.
            scores.append(np.nan)
            errors.append(f"{type(e).__name__}: {e}")
    out = df.copy()
    out["score"] = scores
    out["condition"] = condition
    out["threshold"] = threshold
    out["pred"] = np.where(np.isnan(out["score"]), -1, scores_to_preds(np.nan_to_num(out["score"]), threshold))
    out["error"] = errors
    n_bad = int((out["pred"] == -1).sum())
    if n_bad:
        print(f"[avertissement] {n_bad} image(s) illisibles ignorées dans {condition}")
    return out


def valid_rows(pred_df: pd.DataFrame) -> pd.DataFrame:
    return pred_df[pred_df["pred"] != -1]


# ------------------------------------------------------- Gel du protocole / modèle
def freeze_protocol(checkpoint: str | Path, threshold: float, manifest_path: str | Path,
                    ood_sources: list[str], preprocessing: str, out: str | Path,
                    model_name: str = "resnet18", notes: str = "") -> dict:
    """Écrit un fichier de gel : empreintes du checkpoint et du manifeste, seuil choisi sur VALIDATION.

    À créer après confirmation de A (protocole gelé) et de B (checkpoint final figé),
    AVANT toute évaluation OOD. Si l'un de ces éléments change ensuite, le test OOD devient exploratoire.
    """
    info = {
        "model_name": model_name,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "threshold_from_validation": float(threshold),
        "ood_sources": list(ood_sources),
        "preprocessing": preprocessing,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "notes": notes,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def verify_freeze(freeze_file: str | Path) -> dict:
    """Vérifie que checkpoint et manifeste n'ont pas changé depuis le gel."""
    info = json.loads(Path(freeze_file).read_text())
    for key, shakey in (("checkpoint", "checkpoint_sha256"), ("manifest", "manifest_sha256")):
        if sha256_file(info[key]) != info[shakey]:
            raise RuntimeError(f"{key} modifié depuis le gel : le test OOD ne serait plus confirmatoire.")
    return info


# ---------------------------------------------------------------- Évaluations
def evaluate_split(manifest: pd.DataFrame, split: str, predict_fn: Callable, threshold: float,
                   model_name: str, experiment: str, root: str | Path = ".",
                   results_dir: str | Path = "results", transform=None,
                   condition: str = "original", save: bool = True) -> dict:
    """Évalue un split ; sauvegarde prédictions, métriques, matrice de confusion et ROC."""
    results_dir = Path(results_dir)
    df = manifest[manifest["split"] == split]
    if df.empty:
        raise ValueError(f"Split '{split}' vide dans le manifeste.")
    pred = run_inference(df, predict_fn, transform, root, condition, threshold)
    ok = valid_rows(pred)
    m = compute_metrics(ok["label"], ok["pred"], ok["score"])
    m.update(experiment=experiment, model=model_name, condition=condition, split=split,
             threshold=threshold, n_unreadable=int(len(pred) - len(ok)))
    if save:
        tag = f"{experiment}_{model_name}"
        save_predictions(pred.copy(), results_dir / "predictions" / f"{tag}_predictions.csv")
        append_metrics_row(m, results_dir / "tables" / f"{experiment}_metrics.csv")
        metrics_by_group(ok, "source").to_csv(results_dir / "tables" / f"{tag}_by_source.csv", index=False)
        plot_confusion_matrix([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                              results_dir / "figures" / f"confusion_matrix_{tag}.png",
                              f"{experiment} – {model_name}")
        if len(ok["label"].unique()) == 2:
            plot_roc({model_name: (ok["label"], ok["score"])},
                     results_dir / "figures" / f"roc_{tag}.png", f"ROC – {experiment}")
    return {"metrics": m, "predictions": pred}


def evaluate_ood(manifest: pd.DataFrame, predict_fn: Callable, freeze_file: str | Path,
                 root: str | Path = ".", results_dir: str | Path = "results",
                 model_name: str | None = None) -> dict:
    """Évaluation OOD (générateur inconnu). Refuse de tourner sans gel valide.

    Le seuil vient du fichier de gel (choisi sur validation), jamais du test OOD.
    Les images réelles du split test_ood servent à calculer precision/AUC ; le recall est
    celui des images du générateur inconnu.
    """
    info = verify_freeze(freeze_file)
    check_no_leakage(manifest, info["ood_sources"])
    model_name = model_name or info["model_name"]
    return evaluate_split(manifest, "test_ood", predict_fn, info["threshold_from_validation"],
                          model_name, "ood", root, results_dir)


def compare_standard_ood(results_dir: str | Path = "results") -> pd.DataFrame:
    """Tableau standard vs OOD à partir des vraies mesures sauvegardées."""
    results_dir = Path(results_dir)
    frames = []
    for exp in ("standard", "ood"):
        p = results_dir / "tables" / f"{exp}_metrics.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError("Aucun résultat mesuré : lancer d'abord les évaluations.")
    cols = ["experiment", "model", "n", "accuracy", "precision", "recall", "f1", "roc_auc"]
    table = pd.concat(frames)[cols]
    table.to_csv(results_dir / "tables" / "standard_vs_ood.csv", index=False)
    return table


def load_frozen_settings(ckpt_path: str | Path, model_name: str, results_dir: str | Path = "results") -> dict | None:
    """Pour l'app : seuil validé et vérification que le checkpoint chargé est bien celui qui a été évalué."""
    f = Path(results_dir) / "reports" / f"protocol_freeze_{model_name}.json"
    if not f.exists():
        return None
    info = json.loads(f.read_text())
    return {"threshold": float(info["threshold_from_validation"]),
            "checkpoint_ok": sha256_file(ckpt_path) == info["checkpoint_sha256"],
            "frozen_at": info.get("frozen_at", "?"), "ood_sources": info.get("ood_sources", [])}