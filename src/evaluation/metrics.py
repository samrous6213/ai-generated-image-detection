"""Métriques de classification binaire (Membre C).

Convention de classes (à valider avec le Membre B) :
    0 = real (image réelle)
    1 = fake (image générée par IA)  -> classe "positive"

`score` = probabilité estimée d'être FAKE (classe 1), dans [0, 1].
Toutes les fonctions travaillent à partir de (y_true, y_score) ou (y_true, y_pred)
pour que les résultats soient recalculables depuis les prédictions sauvegardées.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

CLASS_MAPPING = {"real": 0, "fake": 1}
CLASS_NAMES = ["real", "fake"]
PRED_COLUMNS = ["image_id", "path", "source", "split", "condition",
                "label", "score", "pred", "threshold"]


def check_labels(y_true) -> np.ndarray:
    """Vérifie que les labels sont bien 0/1 (mapping real=0, fake=1)."""
    y = np.asarray(y_true)
    values = set(np.unique(y).tolist())
    if not values <= {0, 1}:
        raise ValueError(f"Labels attendus dans {{0,1}} (0=real, 1=fake), reçu : {sorted(values)}")
    return y.astype(int)


def scores_to_preds(y_score, threshold: float = 0.5) -> np.ndarray:
    """Prédiction binaire : fake (1) si score >= seuil."""
    return (np.asarray(y_score, dtype=float) >= threshold).astype(int)


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC (si calculable) et matrice de confusion.

    ROC-AUC vaut NaN si y_score est absent ou si une seule classe est présente
    (ex. images d'un générateur seul, sans images réelles) : ce n'est alors pas défini.
    """
    y_true = check_labels(y_true)
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true et y_pred n'ont pas la même longueur")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    auc = float("nan")
    if y_score is not None and len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, y_score))

    return {
        "n": int(len(y_true)),
        "n_real": int((y_true == 0).sum()),
        "n_fake": int((y_true == 1).sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": auc,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def metrics_from_dataframe(df: pd.DataFrame, threshold: float | None = None) -> dict:
    """Recalcule les métriques depuis un CSV de prédictions (critère de fin du projet)."""
    if threshold is None:
        pred = df["pred"].to_numpy()
    else:
        pred = scores_to_preds(df["score"], threshold)
    return compute_metrics(df["label"], pred, df["score"] if "score" in df else None)


def metrics_by_group(df: pd.DataFrame, group_col: str = "source") -> pd.DataFrame:
    """Métriques par source/générateur/condition.

    Dans un groupe mono-classe, certaines métriques n'ont pas de sens et sont mises à NaN
    (jamais 0 ou 1 trompeur) :
      - groupe 100 % fake : seul `recall` (= accuracy) est interprétable ; precision, F1, AUC = NaN ;
      - groupe 100 % real : seule `specificity` (= accuracy) est interprétable ; recall, precision, F1, AUC = NaN.
    `specificity` = TN / (TN + FP) : part des images réelles correctement reconnues.
    """
    rows = []
    for name, g in df.groupby(group_col):
        m = metrics_from_dataframe(g)
        m["specificity"] = m["tn"] / (m["tn"] + m["fp"]) if (m["tn"] + m["fp"]) else float("nan")
        if m["n_real"] == 0:
            m["precision"] = m["f1"] = m["roc_auc"] = float("nan")
        if m["n_fake"] == 0:
            m["recall"] = m["precision"] = m["f1"] = m["roc_auc"] = float("nan")
        m[group_col] = name
        rows.append(m)
    cols = [group_col] + [c for c in rows[0] if c != group_col]
    return pd.DataFrame(rows)[cols]


def choose_threshold_on_validation(y_true_val, y_score_val, method: str = "youden") -> float:
    """Choisit le seuil UNIQUEMENT sur la validation (jamais sur test ni sur le générateur C).

    method="youden" : maximise TPR - FPR ; method="f1" : maximise le F1.
    """
    y = check_labels(y_true_val)
    s = np.asarray(y_score_val, dtype=float)
    if method == "youden":
        fpr, tpr, thr = roc_curve(y, s)
        ok = np.isfinite(thr)  # roc_curve ajoute un premier seuil infini : on garde score et J alignés
        j = (tpr - fpr)[ok]
        return float(thr[ok][int(np.argmax(j))])
    if method == "f1":
        cands = np.unique(s)
        f1s = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in cands]
        return float(cands[int(np.argmax(f1s))])
    raise ValueError("method doit être 'youden' ou 'f1'")


# ----------------------------------------------------------------- Sauvegardes
def save_predictions(df: pd.DataFrame, path: str | Path) -> Path:
    """Sauvegarde un CSV de prédictions avec les colonnes standard."""
    for c in PRED_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[PRED_COLUMNS].to_csv(path, index=False)
    return path


def append_metrics_row(row: dict, path: str | Path) -> None:
    """Ajoute/écrase une ligne (clé : experiment+condition) dans un CSV de résultats."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        keys = [k for k in ("experiment", "model", "condition") if k in new.columns]
        if keys:
            mask = np.ones(len(old), dtype=bool)
            for k in keys:
                mask &= old[k].astype(str).to_numpy() == str(new[k].iloc[0])
            old = old[~mask]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


# -------------------------------------------------------------------- Figures
def plot_confusion_matrix(cm, path: str | Path, title: str = "Matrice de confusion") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASS_NAMES)
    ax.set_yticks([0, 1], CLASS_NAMES)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title, fontsize=10)
    thr = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc(curves: dict, path: str | Path, title: str = "Courbe ROC") -> Path:
    """curves = {"nom": (y_true, y_score), ...} -> une courbe par entrée."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, (y, s) in curves.items():
        y = check_labels(y)
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Hasard")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path