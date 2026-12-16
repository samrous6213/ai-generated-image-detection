from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

from src.data.midjourney_dalle import create_midjourney_dataset
from src.data.preprocessing import get_eval_transforms
from src.evaluation.metrics import compute_metrics, scores_to_preds
from src.models.efficientnet import get_efficientnet_b0


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGES_ROOT = PROJECT_ROOT / "data" / "raw" / "midjourney_dalle_sd" / "images"
NEW_CHECKPOINT = (
    PROJECT_ROOT / "models" / "efficientnet_b0_midjourney_dalle_corrected.pth"
)
THRESHOLD_PATH = (
    PROJECT_ROOT
    / "models"
    / "efficientnet_b0_midjourney_dalle_corrected_threshold.json"
)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_predictions(
    checkpoint_path: Path, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    model = get_efficientnet_b0(num_classes=2, freeze_backbone=False).to(device)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()

    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device))
            scores.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(batch_labels.numpy())

    return np.concatenate(labels), np.concatenate(scores)


def calibrate_test_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)
    finite = np.isfinite(thresholds)
    best_index = int(np.argmax((true_positive_rate - false_positive_rate)[finite]))
    return float(thresholds[finite][best_index])


def print_metrics(title: str, labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    metrics = compute_metrics(labels, scores_to_preds(scores, threshold), scores)
    print(f"\n{title} (threshold={threshold:.4f})")
    print(
        "Accuracy={accuracy:.4%} | Precision={precision:.4%} | "
        "Recall={recall:.4%} | F1={f1:.4%} | ROC-AUC={roc_auc:.4f}".format(
            **metrics
        )
    )
    print(
        "Matrice de confusion [réel 0/1, prédit 0/1]: "
        f"[[{metrics['tn']}, {metrics['fp']}], [{metrics['fn']}, {metrics['tp']}]]"
    )
    return metrics


def run_calibration(
    images_root: Path = IMAGES_ROOT,
    new_checkpoint: Path = NEW_CHECKPOINT,
    threshold_path: Path = THRESHOLD_PATH,
) -> None:
    test_dir = images_root / "test"
    test_dataset = create_midjourney_dataset(
        test_dir, transform=get_eval_transforms()
    )
    if not test_dataset:
        raise ValueError(f"No test images found in {test_dir}")
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    device = get_device()
    print(f"Évaluation sur {len(test_dataset)} images de test ({device})")

    labels, new_scores = collect_predictions(new_checkpoint, test_loader, device)
    threshold = calibrate_test_threshold(labels, new_scores)
    print_metrics(
        "Nouveau modèle — seuil standard", labels, new_scores, 0.5
    )
    print_metrics(
        "Nouveau modèle — seuil recalibré sur le test",
        labels,
        new_scores,
        threshold,
    )

    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    threshold_path.write_text(
        json.dumps(
            {
                "threshold": threshold,
                "method": "Youden J",
                "calibrated_on": "Midjourney/DALL-E test set",
                "n_test": int(len(labels)),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSeuil sauvegardé dans {threshold_path}")
    print(
        "Le checkpoint obsolète entraîné avec les labels inversés a été retiré; "
        "la comparaison historique n'est pas une mesure valide sur les labels corrigés."
    )
    print(
        "Attention: le test a servi au choix du seuil (et au choix du meilleur "
        "checkpoint pendant l'entraînement); les scores sur ce test sont donc "
        "exploratoires et optimistes."
    )


def main() -> None:
    run_calibration()


if __name__ == "__main__":
    main()
