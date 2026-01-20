import os
from pathlib import Path
import numpy as np
from PIL import Image
import glymur as gl
from torch.utils.data import Dataset

class InvertebrateDataset(Dataset):
    """
    Gère le chargement d'un dossier d'images, compatible JP2 et formats classiques.
    """
    SUPPORTED_EXT = {".jpg", ".png", ".tiff", ".jp2", ".jpx", ".jpm", ".mj2", ".jpf"}
    JP2_EXT = {".jp2", ".jpx", ".jpm", ".mj2", ".jpf"}

    def __init__(self, folder_path, mode='RGB'):
        self.folder_path = Path(folder_path)
        self.mode = mode
        # On filtre les fichiers valides dès l'init
        self.image_paths = [
            p for p in self.folder_path.iterdir() 
            if p.suffix.lower() in self.SUPPORTED_EXT
        ]
        
        if not self.image_paths:
            raise ValueError(f"Aucune image trouvée dans {folder_path}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        return self._load_image(path)

    def _load_image(self, path):
        """Méthode interne pour charger une image selon son extension."""
        suffix = path.suffix.lower()
        
        if suffix in self.JP2_EXT:
            jp2k = gl.Jp2k(str(path))
            if self.mode == "RGB":
                # Attention: glymur retourne parfois [Channels, H, W] ou [H, W, Channels]
                image = jp2k[:] 
                if image.ndim == 3 and image.shape[2] > 3:
                     image = image[:, :, 0:3] # Garder seulement RGB
            elif self.mode == "grayscale":
                # Conversion manuelle via PIL pour le grayscale
                raw = jp2k[:]
                image = np.array(Image.fromarray(raw).convert('L'))
        else:
            # Gestion standard PIL
            target_mode = "L" if self.mode == "grayscale" else "RGB"
            image = np.array(Image.open(path).convert(target_mode))
            
        return image, str(path.name) # On retourne aussi le nom pour le suivi
