import torch.nn as nn
import torchvision.models as models

def get_resnet18(num_classes=2, freeze_backbone=False):
    """ResNet-18 préentraîné, backbone dégelé par défaut."""
    model = models.resnet18(weights="IMAGENET1K_V1")
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    else:
        for param in model.parameters():
            param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model