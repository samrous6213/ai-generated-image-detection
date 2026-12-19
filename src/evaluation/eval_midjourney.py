# eval_midjourney.py
import sys

import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import pandas as pd

from src.models.infer import load_predictor
from src.data.preprocessing import get_eval_transforms

# 1. Charger le modèle corrigé
predictor = load_predictor("models/efficientnet_b0_midjourney_dalle_corrected.pth", threshold=0.6795)

# 2. Charger les images de test
test_dir = "data/raw/midjourney_dalle_sd/images/test"
dataset = datasets.ImageFolder(test_dir, transform=get_eval_transforms())
loader = DataLoader(dataset, batch_size=32, shuffle=False)

# 3. Prédire
y_true, y_scores = [], []
for images, labels in loader:
    for img, label in zip(images, labels):
        # Convertir le tenseur en PIL pour predictor
        pil_img = Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype("uint8"))
        score = predictor(pil_img)
        y_scores.append(score)
        y_true.append(label.item())

# 4. Calculer les métriques
y_pred = [1 if s >= 0.6795 else 0 for s in y_scores]
metrics = {
    "model": "efficientnet_b0_midjourney_dalle_corrected",
    "threshold": 0.6795,
    "n": len(y_true),
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred),
    "recall": recall_score(y_true, y_pred),
    "f1": f1_score(y_true, y_pred),
    "roc_auc": roc_auc_score(y_true, y_scores),
    "tn": confusion_matrix(y_true, y_pred)[0][0],
    "fp": confusion_matrix(y_true, y_pred)[0][1],
    "fn": confusion_matrix(y_true, y_pred)[1][0],
    "tp": confusion_matrix(y_true, y_pred)[1][1],
}

# 5. Sauvegarder
Path("results/tables").mkdir(parents=True, exist_ok=True)
pd.DataFrame([metrics]).to_csv("results/tables/midjourney_dalle_metrics.csv", index=False)
print("✅ midjourney_dalle_metrics.csv généré")
print(metrics)