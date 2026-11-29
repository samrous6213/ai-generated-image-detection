from src.data.dataset import AIImageDataset
from src.data.preprocessing import get_eval_transforms

print("Chargement du dataset GenImage...")
dataset = AIImageDataset(split_name='train', transform=get_eval_transforms())

print(f"✅ Nombre d'images dans le train : {len(dataset)}")