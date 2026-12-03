import pandas as pd
import glob
import os

csv_path = 'data/processed/genimage_splits.csv'
df = pd.read_csv(csv_path)

# On boucle sur les splits (on ajoute test au cas où, mais il n'est pas obligatoire)
for split in ['train', 'val', 'test']:
    # On cherche les images dans data/raw/midjourney/train/ai/ etc.
    paths = glob.glob(f"data/raw/midjourney/{split}/ai/*.png") + \
            glob.glob(f"data/raw/midjourney/{split}/ai/*.jpg")
    
    if not paths:
        print(f"⚠️ Aucune image Midjourney trouvée pour {split} dans data/raw/midjourney/{split}/ai/")
        continue
        
    for path in paths:
        rel_path = os.path.relpath(path, "data/raw")
        # label = 1 (Fake) car Midjourney est un générateur d'IA
        df = pd.concat([df, pd.DataFrame([{'filepath': rel_path, 'label': 1, 'split': split}])], ignore_index=True)
    
    print(f"✅ {len(paths)} images Midjourney ajoutées pour {split}")

df.to_csv(csv_path, index=False)
print(f"\n✅ CSV mis à jour. Total images : {len(df)}")
print(df['split'].value_counts())