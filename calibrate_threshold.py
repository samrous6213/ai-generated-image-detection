# calibrate_threshold.py
import torch
from torch.utils.data import DataLoader
from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_eval_transforms
from src.models.resnet import get_resnet18
from sklearn.metrics import roc_curve
import numpy as np

def find_best_threshold(model_path, device="cpu"):
    device = torch.device(device)
    
    model = get_resnet18(num_classes=2, freeze_backbone=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # On charge la validation standard (SD 1.4 + BigGAN)
    # IMPORTANT: On ne met PAS Midjourney ici, pour respecter le protocole OOD
    val_dataset = AIImageDataset(split_name='val', transform=get_eval_transforms())
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1] # prob de fake
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # Calcul du meilleur seuil (Youden's J)
    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    best_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[best_idx]
    
    print(f"\n✅ Meilleur seuil trouvé : {best_threshold:.4f}")
    print(f"À ce seuil : TPR={tpr[best_idx]:.4f}, FPR={fpr[best_idx]:.4f}")
    print("\n⚠️ Note: Ce seuil est calibré sur les générateurs connus (SD 1.4, BigGAN).")
    print("   Il ne garantit pas une bonne détection sur Midjourney (OOD).")
    
    return best_threshold

if __name__ == "__main__":
    # Adapter le nom du modèle si besoin (resnet18_baseline.pth)
    best_thr = find_best_threshold("models/resnet18_baseline.pth")
    print(f"\n👉 Utilise ce seuil dans inference.py et streamlit_app.py : threshold={best_thr:.4f}")