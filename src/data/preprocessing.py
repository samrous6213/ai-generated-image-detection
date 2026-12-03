from torchvision import transforms
import random
import io
from PIL import Image

class RandomJPEGCompression:
    """Simule une compression JPEG aléatoire (qualité 30 à 90)."""
    def __init__(self, quality_range=(30, 90), p=0.5):
        self.quality_range = quality_range
        self.p = p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        quality = random.randint(*self.quality_range)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")

class RandomGaussianBlur:
    """Applique un flou gaussien aléatoire."""
    def __init__(self, p=0.3):
        self.p = p
    def __call__(self, img):
        if random.random() > self.p:
            return img
        from torchvision.transforms import GaussianBlur
        return GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 2.0))(img)

def get_train_transforms(image_size=224):
    """Transformations d'entraînement robustes (casse les raccourcis)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2)], p=0.3),
        RandomGaussianBlur(p=0.3),
        RandomJPEGCompression(quality_range=(30, 90), p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def get_eval_transforms(image_size=224):
    """Transformations pour validation/test (SANS augmentation)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])