import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_train_transforms, get_eval_transforms
from src.models.efficientnet import get_efficientnet_b0
from src.models.train import train_one_epoch, evaluate
from src.utils.reproductibility import set_seed
import os

def main():
    # 1. Reproductibilité
    set_seed(42)
    
    # 2. Configuration du device
    device = torch.device("cpu")
    print(f"Device utilisé : {device}")

    # 3. Chargement des données
    print("Chargement des données...")
    train_dataset = AIImageDataset(split_name='train', transform=get_train_transforms())
    val_dataset = AIImageDataset(split_name='val', transform=get_eval_transforms())

    # 4. Échantillonnage (mêmes paramètres que la baseline ResNet pour équité)
    train_subset = Subset(train_dataset, range(5000))
    val_subset = Subset(val_dataset, range(1000))

    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)

    print(f"Images d'entraînement utilisées : {len(train_subset)}")
    print(f"Images de validation utilisées : {len(val_subset)}")

    # 5. Initialisation du modèle EfficientNet-B0
    model = get_efficientnet_b0(num_classes=2, freeze_backbone=False).to(device)

    # 6. Fonction de perte et optimiseur
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001) 
    
    # 7. Hyperparamètres
    epochs = 3 
    best_val_acc = 0.0

    # 8. Boucle d'entraînement
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch+1}/{epochs} ---")
        
        # Entraînement
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        
        # Validation
        val_loss, val_acc = evaluate(model, val_loader, criterion, device) 
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # 9. Sauvegarde du meilleur modèle (sur la validation)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            if not os.path.exists("models"):
                os.makedirs("models")
            
            save_path = "models/efficientnet_b0_baseline.pth"
            torch.save(model.state_dict(), save_path)
            print(f"🌟 Nouveau meilleur modèle sauvegardé dans {save_path} (Val Acc: {best_val_acc:.2f}%) !")

    print(f"\n✅ Entraînement EfficientNet terminé ! Meilleure précision de validation : {best_val_acc:.2f}%")

if __name__ == "__main__":
    main()