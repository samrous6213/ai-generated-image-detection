import torch.nn as nn
import torchvision.models as models

def get_efficientnet_b0(num_classes=2, freeze_backbone=False):
    """
    Charge EfficientNet-B0 préentraîné sur ImageNet et adapte la dernière couche
    pour une classification binaire (réelle vs IA).
    """
    # 1. Chargement du modèle préentraîné
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    
    # 2. Gestion du transfert d'apprentissage (gel du backbone)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
            
    # 3. Adaptation de la couche de classification
    # EfficientNet utilise un bloc 'classifier' contenant un Dropout et une Linear
    # On remplace uniquement la couche Linear finale (index 1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model