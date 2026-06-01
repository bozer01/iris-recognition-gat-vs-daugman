"""
Configuration de l'inférence
=============================

Centralise les constantes propres à chaque dataset (CASIA-Iris-Distance,
UBIRIS.v2). Les valeurs reproduisent celles utilisées à l'entraînement.
"""

from dataclasses import dataclass

import torch


# ===================================================================
#                       PARAMÈTRES COMMUNS
# ===================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Géométrie des landmarks (8 anneaux × 64 points = 512)
N_RINGS = 8
N_PTS_PER_RING = 64
N_LMK = N_RINGS * N_PTS_PER_RING

# Résolution de l'iris normalisé (sortie LCHU / Daugman)
NORMALIZED_HEIGHT = 600
NORMALIZED_WIDTH = 1500


# ===================================================================
#                    CONFIGURATIONS PAR DATASET
# ===================================================================
@dataclass(frozen=True)
class DatasetConfig:
    """
    Paramètres spécifiques à un dataset.

    Attributes
    ----------
    name : str
        Nom court ("CASIA" ou "UBIRIS").
    base_dir : str
        Racine du dataset sur disque.
    model_path : str
        Chemin vers les poids `.pth` du modèle entraîné.
    img_h, img_w : int
        Dimensions d'entrée du réseau (différentes entre CASIA et UBIRIS).
    gat_in_channels : int
        Dimension d'entrée du GAT.
        - CASIA = 5 (x, y + 3 features polaires : nr, cos θ, sin θ).
        - UBIRIS = 2 (juste x, y).
    use_ring_graph : bool
        - True  : graphe en anneaux 8×64 avec diagonales (CASIA).
        - False : graphe linéaire simple (UBIRIS).
    geom_clamp_to_image : bool
        Si True, le post-traitement clamp les landmarks aux dimensions
        de l'image (UBIRIS). Pour CASIA, désactivé.
    output_dir : str
        Dossier de sauvegarde des codes iris JSON / binaires.
    """

    name: str
    base_dir: str
    model_path: str
    img_h: int
    img_w: int
    gat_in_channels: int
    use_ring_graph: bool
    geom_clamp_to_image: bool
    output_dir: str = "./output_iris_codes"


# Valeurs par défaut (à adapter selon ton arborescence locale)
CASIA_CONFIG = DatasetConfig(
    name="CASIA",
    base_dir=r"C:\Users\Bozer\Desktop\ve\BD_Casia-distance",
    model_path=r"C:\Users\Bozer\Desktop\ve\BD_Casia-distance\Model\CasiaModelV4.pth",
    img_h=480,
    img_w=640,
    gat_in_channels=5,
    use_ring_graph=True,
    geom_clamp_to_image=False,
    output_dir=r"C:\Users\Bozer\Desktop\ve\output_iris_codes",
)

UBIRIS_CONFIG = DatasetConfig(
    name="UBIRIS",
    base_dir=r"C:\Users\Bozer\Desktop\BDU_prepared",
    model_path=r"C:\Users\Bozer\Desktop\BDU_prepared\N_lmk512_geom_postproc.pth",
    img_h=300,
    img_w=400,
    gat_in_channels=2,
    use_ring_graph=False,
    geom_clamp_to_image=True,
    output_dir=r"C:\Users\Bozer\Desktop\BDU_prepared\output_iris_codes",
)
