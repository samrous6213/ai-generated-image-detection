import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import os

class AIImageDataset(Dataset):
    def __init__(self, csv_file='data/processed/genimage_splits.csv', split_name='train', transform=None):
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data['split'] == split_name].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 🚨 LA CORRECTION EST ICI 🚨
        # On ajoute "data/raw/" devant le chemin du CSV
        img_path = os.path.join("data", "raw", row['filepath'])
        
        label = int(row['label'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # Sécurité : si l'image n'est toujours pas trouvée, on met du noir (mais on affiche un avertissement)
            if idx == 0:
                print(f"⚠️ ERREUR DE CHEMIN : Impossible de trouver {img_path}")
            image = Image.new('RGB', (224, 224), color='black')
            
        if self.transform:
            image = self.transform(image)
            
        return image, label