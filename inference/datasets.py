"""
Datasets PyTorch pour l'inférence
==================================

Deux classes :

  * :class:`CasiaInferenceDataset` — pour CASIA-Iris-Distance : ne lit
    que (image RGB, iris_edge), redimensionne à 480×640.
  * :class:`UbirisDataset` — pour UBIRIS.v2 : lit également les masques
    iris/pupille et les landmarks GT (utiles pour la visualisation et la
    comparaison), redimensionne à 300×400.
"""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class CasiaInferenceDataset(Dataset):
    """
    Charge des paires (image RGB, iris_edge) depuis l'arborescence
    standard CASIA.

    Parameters
    ----------
    base_dir : str
        Racine du dataset (contient les sous-dossiers ``image|Im|images``
        et ``iris_edge``).
    split : str
        Sous-dossier de split (ex. ``"train"``, ``"val"``, ``"test"``).
        Passer ``""`` pour pointer directement sur ``base_dir``.
    img_h, img_w : int
        Dimensions de redimensionnement de l'image (480×640 par défaut).
    """

    def __init__(self, base_dir: str, split: str = "",
                 img_h: int = 480, img_w: int = 640):
        super().__init__()
        self.base_dir = base_dir
        self.split = split
        self.img_h = img_h
        self.img_w = img_w

        # Recherche du dossier d'images (plusieurs noms possibles)
        candidates = [
            os.path.join(base_dir, split, "image"),
            os.path.join(base_dir, split, "Im"),
            os.path.join(base_dir, split, "images"),
        ]
        self.image_dir = next((d for d in candidates if os.path.isdir(d)), None)
        if self.image_dir is None:
            raise FileNotFoundError(
                f"Aucun dossier image trouvé parmi: {candidates}"
            )

        self.iris_edge_dir = os.path.join(base_dir, split, "iris_edge")
        if not os.path.isdir(self.iris_edge_dir):
            raise FileNotFoundError(f"Dossier manquant: {self.iris_edge_dir}")

        # Index des fichiers (image + carte de contour iris correspondante)
        image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
        self.items = []
        for fn in sorted(os.listdir(self.image_dir)):
            if not fn.lower().endswith(image_exts):
                continue
            base = os.path.splitext(fn)[0]
            edge = base + ".png"
            if os.path.exists(os.path.join(self.iris_edge_dir, edge)):
                self.items.append((fn, edge))

        if not self.items:
            raise RuntimeError(
                f"Aucune paire (image, iris_edge) trouvée dans {self.image_dir}"
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        fn_img, fn_edge = self.items[idx]

        # Image RGB
        img_path = os.path.join(self.image_dir, fn_img)
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image introuvable: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_w, self.img_h),
                          interpolation=cv2.INTER_LINEAR)

        # Carte binaire "iris_edge"
        edge_path = os.path.join(self.iris_edge_dir, fn_edge)
        edge = cv2.imread(edge_path, cv2.IMREAD_GRAYSCALE)
        if edge is None:
            raise FileNotFoundError(f"Edge introuvable: {edge_path}")
        edge = cv2.resize(edge, (self.img_w, self.img_h),
                           interpolation=cv2.INTER_NEAREST)
        edge = (edge > 127).astype(np.float32)

        # Tensor 4 canaux : RGB [0,1] + edge binaire
        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        edge_t = torch.from_numpy(edge).unsqueeze(0)
        x4c = torch.cat([img_t, edge_t], dim=0)
        return x4c, img, fn_img


class UbirisDataset(Dataset):
    """
    Variante UBIRIS.v2 : également les masques GT et les landmarks.

    Attendue : arborescence avec ``image_dir/``, ``iris_mask_dir/``,
    ``pupil_mask_dir/``, ``iris_edge_dir/``, ``landmarks_dir/``.
    """

    def __init__(self, image_dir: str, iris_mask_dir: str, pupil_mask_dir: str,
                 iris_edge_dir: str, landmarks_dir: str,
                 img_h: int = 300, img_w: int = 400):
        super().__init__()
        self.image_dir = image_dir
        self.iris_mask_dir = iris_mask_dir
        self.pupil_mask_dir = pupil_mask_dir
        self.iris_edge_dir = iris_edge_dir
        self.lmk_dir = landmarks_dir
        self.img_h = img_h
        self.img_w = img_w

        image_exts = (".jpg", ".jpeg", ".png", ".tiff")
        self.items = []
        for fn in sorted(os.listdir(image_dir)):
            if not fn.lower().endswith(image_exts):
                continue
            base = os.path.splitext(fn)[0]
            fn_iri = fn_pup = fn_edge = base + ".png"
            fn_lmk = base + ".npy"
            paths = [
                os.path.join(iris_mask_dir, fn_iri),
                os.path.join(pupil_mask_dir, fn_pup),
                os.path.join(iris_edge_dir, fn_edge),
                os.path.join(landmarks_dir, fn_lmk),
            ]
            if all(os.path.exists(p) for p in paths):
                self.items.append((fn, fn_iri, fn_pup, fn_edge, fn_lmk))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        fn_img, fn_iri, fn_pup, fn_edge, fn_lmk = self.items[idx]
        H, W = self.img_h, self.img_w

        img = cv2.imread(os.path.join(self.image_dir, fn_img))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        iri = cv2.imread(os.path.join(self.iris_mask_dir, fn_iri), cv2.IMREAD_GRAYSCALE)
        pup = cv2.imread(os.path.join(self.pupil_mask_dir, fn_pup), cv2.IMREAD_GRAYSCALE)
        edge = cv2.imread(os.path.join(self.iris_edge_dir, fn_edge), cv2.IMREAD_GRAYSCALE)

        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        iri = cv2.resize(iri, (W, H), interpolation=cv2.INTER_NEAREST)
        pup = cv2.resize(pup, (W, H), interpolation=cv2.INTER_NEAREST)
        edge = cv2.resize(edge, (W, H), interpolation=cv2.INTER_NEAREST)

        iri = (iri > 127).astype(np.uint8)
        pup = (pup > 127).astype(np.uint8)
        edge = (edge > 127).astype(np.uint8)

        # Masque GT en 3 classes : 0 = fond, 1 = iris seul, 2 = pupille
        mask = np.zeros((H, W), np.uint8)
        mask[pup == 1] = 2
        mask[(iri == 1) & (pup == 0)] = 1

        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        mask_t = torch.from_numpy(mask).long()
        edge_in = torch.from_numpy(edge.astype(np.float32)).unsqueeze(0)
        contour_gt = torch.from_numpy(edge.astype(np.uint8)).unsqueeze(0)
        lmk_gt = torch.from_numpy(np.load(os.path.join(self.lmk_dir, fn_lmk))).float()

        x4c = torch.cat([img_t, edge_in], dim=0)
        return x4c, mask_t, contour_gt, lmk_gt
