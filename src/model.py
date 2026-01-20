import torch
import timm
from PIL import Image
from timm.data import resolve_model_data_config, create_transform
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap

class FeatureExtractor:
    def __init__(self, model_name="convnextv2_tiny.fcmae_ft_in22k_in1k", device=None, deeplayers=False, layer=3):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading model on {self.device}...")
        self.layer = layer if deeplayers else None
        if not deeplayers:
            # Initialisation du modèle
            self.model = timm.create_model(
                model_name, 
                pretrained=True, 
                features_only=False, 
                num_classes=0 # Pour obtenir les embeddings
            ).to(self.device).eval()
        else:
            # Initialisation du modèle
            self.model = timm.create_model(
                model_name, 
                pretrained=True, 
                features_only=True, 
                out_indices=[layer], # Indice de la couche profonde
                num_classes=0 # Pour obtenir les embeddings
            ).to(self.device).eval()
        
        # Configuration automatique des transformations
        config = resolve_model_data_config(self.model)
        self.transform = create_transform(**config, is_training=False)

    def extract_patches_features(self, patches, batch_size=32):
        """
        Traite une liste de patchs numpy et retourne les embeddings.
        """
        patches_embed = []
        
        # Traitement par batch pour éviter OOM (Out Of Memory)
        for i in range(0, len(patches), batch_size):
            batch_np = patches[i : i + batch_size]
            batch_tensors = []
            
            for p in batch_np:
                # Transformation PIL -> Tensor normalisé
                img_pil = Image.fromarray(p)
                batch_tensors.append(self.transform(img_pil))
            
            # Stack et envoi sur GPU
            batch_input = torch.stack(batch_tensors).to(self.device)
            
            with torch.no_grad():
                features = self.model(batch_input)[0] if self.layer else self.model(batch_input)
            
            patches_embed.append(features.cpu())

        return torch.cat(patches_embed)

class SimilarityCalculator:
    """Classe statique ou utilitaire pour calculer les cartes de différences."""
    
    @staticmethod
    def compute_difference_map(features1, features2, method='cos', lp_p=2, shape=None):
        """
        Calcule la carte de différence et la redimensionne selon la grille originale.
        shape: tuple (n_rows, n_cols) pour le reshape
        """
        if method == 'cos':
            cos = torch.nn.CosineSimilarity(dim=-1)
            diff = 1 - cos(features1, features2)
        elif method == 'Lp':
            dist = torch.nn.PairwiseDistance(p=lp_p)
            diff = dist(features1, features2)
        else:
            raise ValueError("Method must be 'cos' or 'Lp'")
            
        diff_np = diff.numpy()
        
        if shape:
            # Calcul automatique de la forme si non fournie (basé sur le code original)
            # Mais c'est plus sûr de passer n_rows/n_cols explicitement calculés avant
            return diff_np.reshape(shape)
        return diff_np

class Visualizer:
    """Classe statique ou utilitaire pour effectuer les visualisations t-SNE/UMAP."""
    
    @staticmethod
    def compute_projections(features, method='t-SNE', components=2):
        # A utiliser avec deeplayers=False
        feats_np = features.cpu().numpy()
        
        if method == 'PCA':
            print("Computing PCA")
            pca = PCA(n_components=components)
            feats = pca.fit_transform(feats_np)
            
        elif method == 't-SNE':
            print("Computing t-SNE")
            # Pré-réduction PCA pour stabiliser t-SNE
            pca_pre = PCA(n_components=50)
            feats_pca = pca_pre.fit_transform(feats_np)
            
            tsne = TSNE(
                n_components=components,
                perplexity=30,       # Plus élevé = favorise la structure globale
                init='pca',          # Pour la stabilité
                learning_rate='auto',
                random_state=42,
                metric='cosine'      # Adapté aux espaces de haute dimension
            )
            feats = tsne.fit_transform(feats_pca)
            
        elif method == 'UMAP':
            print("Computing UMAP")
            umapx = umap.UMAP(
                n_components=components,
                n_neighbors=15,      # Taille du voisinage (similaire à perplexity)
                min_dist=0.1,        # 0.1 = clusters compacts/ 0.5 = clusters lâches
                metric='cosine',     # Adapté aux espaces de haute dimension
                random_state=42
            )
            feats = umapx.fit_transform(feats_np)
            
        else:
            raise ValueError("Method must be 't-SNE', 'UMAP' or 'PCA'")
            
        return feats