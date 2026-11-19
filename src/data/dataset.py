import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class AIImageDataset(Dataset):
    def __init__(self, csv_file='data/processed/genimage_splits.csv', split_name='train', transform=None):
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data['split'] == split_name].reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # A a nommé la colonne 'filepath' (et non 'path')
        img_path = row['filepath']
        
        # A a nommé la colonne 'label' (et non 'class')
        label = int(row['label'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            # Si l'image n'est pas sur ton PC, on crée une image noire
            image = Image.new('RGB', (224, 224), color='black')
            
        if self.transform:
            image = self.transform(image)
            
        return image, label