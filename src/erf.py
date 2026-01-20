import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def visualize_erf_gradient(feature_extractor, image_np, grid_pos=(0, 0)):
    model = feature_extractor.model
    if feature_extractor.layer==None:
        print("Il faut choisir un modèle pour l'extraction intermédiaire ")
        return None
    device = feature_extractor.device
    transform = feature_extractor.transform
    
    img_pil = Image.fromarray(image_np)
    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    
    # On autorise PyTorch à calculer les dérivées par rapport aux pixels
    img_tensor.requires_grad = True
    model.eval()
    features = model(img_tensor)[0]
    u, v = grid_pos
    target_vector = features[0, :, u, v]
    score = torch.norm(target_vector)
    model.zero_grad()
    score.backward()
    gradients = img_tensor.grad.detach().cpu().numpy()[0]
    grad_map = np.sum(np.abs(gradients), axis=0)
    grad_map = (grad_map - grad_map.min()) / (grad_map.max() - grad_map.min())
    ind = np.indices(grad_map.shape)
    thr = 0.5
    grad_thr = np.where(grad_map > thr, grad_map, 0)
    s = np.sum(grad_thr)
    y = np.sum(ind[0] * grad_thr) / s
    x = np.sum(ind[1] * grad_thr) / s
    
    plt.figure(figsize=(12, 12))
    plt.subplot(1, 2, 1)
    plt.imshow(image_np)
    plt.title("Patch Original")
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(grad_map, cmap='jet', alpha=1)
    stride,start=32,16
    cx = start+v*stride
    cy = start+u*stride
    plt.plot(cx, cy, 's', markerfacecolor='none', markeredgecolor='white', markersize=44, markeredgewidth=1, alpha=0.5)
    plt.plot(cx, cy, 'wx', markersize=4, markeredgewidth=2, label='Centre de TRF', alpha=1)
    plt.plot(x, y, 'kx', markersize=4, markeredgewidth=2, label="Centre d'ERF (Threshold 0.5)", alpha=1)
    plt.title(f"ERF Réel {grid_pos}")
    plt.axis('off')
    plt.legend()
    plt.show()

    return grad_map