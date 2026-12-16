# calibrate_threshold.py
import torch
from torch.utils.data import DataLoader
from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_eval_transforms
from src.models.resnet import get_resnet18
from sklearn.metrics import roc_curve
import numpy as np

def get_default_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_best_threshold(model_path, device=None):
    if device is None: device = get_default_device()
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
    print("=== CALIBRATION RESNET-18 ===")
    best_thr_resnet = find_best_threshold("models/resnet18_baseline.pth")
    
    print("\n=== CALIBRATION EFFICIENTNET-B0 ===")
    # On doit adapter le chargement du modèle pour EfficientNet
    from src.models.efficientnet import get_efficientnet_b0
    
    # (Le script actuel charge ResNet en dur, on va faire une petite entorse pour EfficientNet)
    # Pour faire simple, on va juste copier la fonction avec EfficientNet
    import torch
    from sklearn.metrics import roc_curve
    import numpy as np
    from torch.utils.data import DataLoader
    from src.data.dataset import AIImageDataset
    from src.data.preprocessing import get_eval_transforms

    device = get_default_device()
    model = get_efficientnet_b0(num_classes=2, freeze_backbone=False)
    model.load_state_dict(torch.load("models/efficientnet_b0_baseline.pth", map_location=device))
    model.to(device)
    model.eval()

    val_dataset = AIImageDataset(split_name='val', transform=get_eval_transforms())
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())

    fpr, tpr, thresholds = roc_curve(all_labels, all_probs)
    best_idx = np.argmax(tpr - fpr)
    best_threshold_eff = thresholds[best_idx]
    
    print(f"\n✅ Meilleur seuil EfficientNet trouvé : {best_threshold_eff:.4f}")
    print(f"À ce seuil : TPR={tpr[best_idx]:.4f}, FPR={fpr[best_idx]:.4f}")
    
    print("\n👉 RÉSUMÉ POUR L'APPLICATION :")
    print(f"Seuil ResNet-18      : {best_thr_resnet:.4f}")
    print(f"Seuil EfficientNet-B0: {best_threshold_eff:.4f}")
