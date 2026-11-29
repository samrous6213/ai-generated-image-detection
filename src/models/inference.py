import torch
from PIL import Image
from src.models.resnet import get_resnet18
from src.data.preprocessing import get_eval_transforms

class Detector:
    def __init__(self, model_path="models/resnet18_baseline.pth", device="cpu"):
        self.device = torch.device(device)
        
        # On charge l'architecture
        self.model = get_resnet18(num_classes=2, freeze_backbone=False)
        
        # On charge les poids entraînés (ton travail !)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval() # Mode évaluation
        
        # On utilise exactement les mêmes transforms que la validation
        self.transform = get_eval_transforms()

    def predict(self, image_path):
        """
        Prend le chemin d'une image et renvoie un dictionnaire.
        """
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            
            # prob_fake = probabilité que ce soit de l'IA (classe 1)
            prob_fake = probabilities[0][1].item()
            prob_real = probabilities[0][0].item()
            
            label = "fake" if prob_fake > 0.5 else "real"
            
        return {
            "label": label,
            "probability_real": prob_real,
            "probability_fake": prob_fake
        }