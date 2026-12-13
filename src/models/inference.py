import torch
from PIL import Image
from src.models.resnet import get_resnet18
from src.data.preprocessing import get_eval_transforms

# Seuils calibrés sur la validation (critère de Youden, calibrate_threshold.py)
THRESHOLDS = {"resnet18": 0.4390, "efficientnet_b0": 0.5499}


def _build_model(state):
    """ResNet-18 a 'fc.weight', EfficientNet-B0 a 'classifier.1.weight'."""
    if "classifier.1.weight" in state:
        try:
            from src.models.efficientnet import get_efficientnet_b0
            return get_efficientnet_b0(num_classes=2), "efficientnet_b0"
        except ImportError:
            from torchvision import models
            m = models.efficientnet_b0(weights=None)
            m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 2)
            return m, "efficientnet_b0"
    return get_resnet18(num_classes=2, freeze_backbone=False), "resnet18"


class Detector:
<<<<<<< Updated upstream
    def __init__(self, model_path="models/resnet18_baseline.pth", device="cpu", threshold=0.5):
=======
    def __init__(self, model_path="models/resnet18_baseline.pth", device="cpu", threshold=None):
>>>>>>> Stashed changes
        self.device = torch.device(device)

        state = torch.load(model_path, map_location=self.device)
        self.model, self.arch = _build_model(state)
        self.model.load_state_dict(state)
        self.model.to(self.device)
        self.model.eval()

        # Seuil calibré du modèle chargé, sauf si on en impose un
        self.threshold = THRESHOLDS[self.arch] if threshold is None else threshold

        self.transform = get_eval_transforms()

    def predict(self, image_path):
        """Prend le chemin d'une image et renvoie un dictionnaire."""
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            probabilities = torch.softmax(self.model(image_tensor), dim=1)
            prob_fake = probabilities[0][1].item()  # classe 1 = IA
            prob_real = probabilities[0][0].item()
            label = "fake" if prob_fake > self.threshold else "real"

        return {
            "label": label,
            "probability_real": prob_real,
            "probability_fake": prob_fake,
<<<<<<< Updated upstream
            "threshold_used": self.threshold
=======
            "threshold_used": self.threshold,
>>>>>>> Stashed changes
        }