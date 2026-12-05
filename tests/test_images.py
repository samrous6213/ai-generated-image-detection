import torch
from torch.utils.data import DataLoader, Subset
from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_train_transforms
import matplotlib.pyplot as plt
import numpy as np

print("Chargement du dataset...")
dataset = AIImageDataset(split_name='train', transform=get_train_transforms())

# On prend les 10 premières images
subset = Subset(dataset, range(10))
loader = DataLoader(subset, batch_size=10, shuffle=False)

# On récupère les images et les labels
images, labels = next(iter(loader))

print("Labels des 10 premières images :", labels.numpy())
print("Forme des images :", images.shape) # Doit être [10, 3, 224, 224]

# On va afficher la moyenne des pixels pour voir si les images sont différentes
for i in range(3):
    print(f"Moyenne des pixels de l'image {i} : {images[i].mean().item():.4f}")

# On sauvegarde une image pour la regarder
img_to_save = images[0].permute(1, 2, 0).numpy()
# On dénormalise pour pouvoir l'afficher
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
img_to_save = std * img_to_save + mean
img_to_save = np.clip(img_to_save, 0, 1)

plt.imsave("debug_image.png", img_to_save)
print("✅ Image sauvegardée sous le nom 'debug_image.png'. Ouvre-la pour voir si c'est une vraie image ou du bruit !")