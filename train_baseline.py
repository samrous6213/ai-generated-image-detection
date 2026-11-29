import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_train_transforms, get_eval_transforms
from src.models.resnet import get_resnet18
from src.models.train import train_one_epoch, evaluate
from src.utils.reproductibility import set_seed  # 🚨 NOUVEAU : Import des seeds
import os

# 🚨 NOUVEAU : On fixe les seeds au tout début pour la reproductibilité
set_seed(42) 

# Configuration du device 
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"Device utilisé : {device}")

print("Chargement des données...")
train_dataset = AIImageDataset(split_name='train', transform=get_train_transforms())
val_dataset = AIImageDataset(split_name='val', transform=get_eval_transforms())

# train_loader et val_loader avec batch_size=32
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print(f"Images d'entraînement utilisées : {len(train_dataset)}")
print(f"Images de validation utilisées : {len(val_dataset)}")

# Modèle dégelé
model = get_resnet18(num_classes=2, freeze_backbone=False).to(device)

criterion = nn.CrossEntropyLoss()
# Si MPS plante sur la loss, force le calcul sur CPU :
# criterion = criterion.to("cpu") # (à décommenter seulement si on a une erreur)
# Learning rate remonté à 0.001 pour que le modèle apprenne plus vite
optimizer = optim.Adam(model.parameters(), lr=0.001) 
epochs = 5 

# 🚨 NOUVEAU : On initialise la meilleure accuracy à 0
best_val_acc = 0.0

for epoch in range(epochs):
    print(f"\n--- Epoch {epoch+1}/{epochs} ---")
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    
    val_loss, val_acc = evaluate(model, val_loader, criterion, device) 
    print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    # 🚨 NOUVEAU : On sauvegarde UNIQUEMENT si le modèle s'est amélioré sur la validation
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        if not os.path.exists("models"):
            os.makedirs("models")
        torch.save(model.state_dict(), "models/resnet18_baseline.pth")
        print(f"🌟 Nouveau meilleur modèle sauvegardé (Val Acc: {best_val_acc:.2f}%) !")

print(f"\n✅ Entraînement terminé ! Meilleure précision de validation : {best_val_acc:.2f}%")