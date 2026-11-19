import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_train_transforms, get_eval_transforms
from src.models.resnet import get_resnet18
from src.models.train import train_one_epoch, evaluate

device = torch.device("cpu")
print(f"Device utilisé : {device}")

print("Chargement des données...")
train_dataset = AIImageDataset(split_name='train', transform=get_train_transforms())
val_dataset = AIImageDataset(split_name='val', transform=get_eval_transforms())

# On ne prend que 1000 images pour que ça tourne vite
train_subset = Subset(train_dataset, range(1000))
val_subset = Subset(val_dataset, range(200))

train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

print(f"Images d'entraînement : {len(train_subset)}")
print(f"Images de validation : {len(val_subset)}")

# Création du modèle ResNet-18 (gelé)
model = get_resnet18(num_classes=2, freeze_backbone=True).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=1e-3) 
epochs = 2 

for epoch in range(epochs):
    print(f"\n--- Epoch {epoch+1}/{epochs} ---")
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

# On sauvegarde le modèle
import os
if not os.path.exists("models"):
    os.makedirs("models")
torch.save(model.state_dict(), "models/resnet18_baseline.pth")
print("✅ Entraînement terminé et modèle sauvegardé !")