import torch.nn as nn
import torchvision.models as models

def get_efficientnet_b0(num_classes=2, freeze_backbone=False):
    """
    EfficientNet-B0 préentraîné sur ImageNet.
    Par défaut, le backbone est dégelé (freeze_backbone=False) pour permettre
    l'apprentissage des artefacts spécifiques aux images générées par IA.
    """
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    else:
        for param in model.parameters():
            param.requires_grad = True
            
    # Remplacement de la couche de classification finale
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model