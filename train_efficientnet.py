import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_train_transforms, get_eval_transforms
from src.models.efficientnet import get_efficientnet_b0
from src.models.train import train_one_epoch, evaluate
from src.utils.reproductibility import set_seed
import os

def main():
    set_seed(42)
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ Utilisation de MPS (GPU Mac)")
    else:
        device = torch.device("cpu")
        print("⚠️ MPS non disponible, utilisation du CPU")

    print("Chargement des données...")
    train_dataset = AIImageDataset(split_name='train', transform=get_train_transforms())
    val_dataset = AIImageDataset(split_name='val', transform=get_eval_transforms())

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    print(f"Images d'entraînement : {len(train_dataset)}")
    print(f"Images de validation : {len(val_dataset)}")

    model = get_efficientnet_b0(num_classes=2, freeze_backbone=False).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    
    epochs = 10
    best_val_acc = 0.0

    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        
        val_loss, val_acc = evaluate(model, val_loader, criterion, device) 
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if not os.path.exists("models"):
                os.makedirs("models")
            save_path = "models/efficientnet_b0_baseline.pth"
            torch.save(model.state_dict(), save_path)
            print(f"🌟 Meilleur modèle sauvegardé (Val Acc: {best_val_acc:.2f}%) !")

    print(f"\n✅ Entraînement EfficientNet terminé ! Meilleure précision : {best_val_acc:.2f}%")

if __name__ == "__main__":
    main()