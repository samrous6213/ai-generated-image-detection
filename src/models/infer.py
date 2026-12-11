"""Adaptateur d'inférence (Membre C) au-dessus du code de B.

Réutilise EXACTEMENT `get_resnet18` (src/models/resnet.py) et `get_eval_transforms`
(src/data/preprocessing.py) de B : aucune seconde version du modèle ni du prétraitement.

Contrat : predictor = load_predictor(ckpt) ; predictor(PIL.Image) -> proba "fake" (classe 1).
Mapping supposé : sortie 0 = real, sortie 1 = fake (label du manifeste de A : 0=real, 1=fake).
"""
from __future__ import annotations

from pathlib import Path


class Predictor:
    def __init__(self, model, transform, device, threshold: float, model_name: str):
        self.model, self.transform, self.device = model, transform, device
        self.threshold, self.model_name = threshold, model_name

    def __call__(self, img) -> float:
        import torch
        x = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return float(torch.softmax(self.model(x), dim=1)[0, 1].item())


def get_device(prefer: str | None = None):
    import torch
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_model(state: dict, arch: str | None):
    """Construit l'architecture de B. Auto-détection : EfficientNet-B0 a 'classifier.1.weight', ResNet-18 a 'fc.weight'."""
    import torch
    if arch is None:
        arch = "efficientnet_b0" if "classifier.1.weight" in state else "resnet18"
    if arch == "resnet18":
        from src.models.resnet import get_resnet18
        return get_resnet18(num_classes=2, freeze_backbone=False), arch
    if arch == "efficientnet_b0":
        try:  # on réutilise le code de B s'il existe
            from src.models.efficientnet import get_efficientnet_b0  # type: ignore
            return get_efficientnet_b0(num_classes=2), arch
        except ImportError:
            from torchvision import models
            m = models.efficientnet_b0(weights=None)
            m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 2)
            return m, arch
    raise ValueError(f"Architecture inconnue : {arch}")


def load_predictor(checkpoint_path: str | Path = "models/resnet18_baseline.pth",
                   device=None, threshold: float = 0.5499, arch: str | None = None) -> Predictor:
    import torch
    from src.data.preprocessing import get_eval_transforms

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint_path}")
    if checkpoint_path.is_dir():
        raise IsADirectoryError(f"{checkpoint_path} est un dossier (fichier .pth extrait par erreur ?)")
    device = device or get_device()
    state = torch.load(checkpoint_path, map_location="cpu")
    state = state.get("model_state_dict", state) if isinstance(state, dict) else state
    model, arch = _build_model(state, arch)
    model.load_state_dict(state)  # strict : échoue si l'architecture ne correspond pas
    model.to(device).eval()
    return Predictor(model, get_eval_transforms(), device, threshold, f"{arch}_baseline")