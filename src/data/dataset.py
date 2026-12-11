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
        
        # On ajoute data/raw/ devant le chemin du CSV
        img_path = os.path.join("data", "raw", row['filepath'])
        
        # On s'assure que les labels sont bien 0 (real) ou 1 (fake)
        label = int(row['label'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            image = Image.new('RGB', (224, 224), color='black')
            
        # 🚨 CORRECTION ICI : une seule ligne suffit !
        if self.transform:
            image = self.transform(image)
            
        return image, label