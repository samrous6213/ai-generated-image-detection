import torch
import numpy as np
import random

def set_seed(seed=42):
    """Fixe les seeds pour garantir la reproductibilité des expériences."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Optionnel : rendre les opérations CUDA déterministes
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False