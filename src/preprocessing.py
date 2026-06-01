"""
Module de pré-traitement des images d'iris
===========================================

Fournit les utilitaires pour charger les iris normalisés depuis
le disque et les préparer (redimensionnement, conversion en float32)
avant l'extraction de caractéristiques.
"""

import cv2
import numpy as np

from .config import config


def load_and_preprocess_final(image_path):
    """
    Charge une image d'iris normalisé et la prépare pour l'extraction.

    Étapes :
      1. Lecture en niveaux de gris.
      2. Redimensionnement aux dimensions cibles (IMG_WIDTH × IMG_HEIGHT).
      3. Conversion en float32 dans l'intervalle [0, 1].

    Parameters
    ----------
    image_path : str
        Chemin absolu vers le fichier image (PNG, BMP, JPG...).

    Returns
    -------
    np.ndarray or None
        Image en float32 de forme (IMG_HEIGHT, IMG_WIDTH), ou ``None``
        si la lecture a échoué.
    """
    # Lecture en niveaux de gris (les iris normalisés sont monochromes)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Redimensionnement à la résolution standard du pipeline
    img = cv2.resize(img, (config.IMG_WIDTH, config.IMG_HEIGHT))

    # Conversion en flottants normalisés [0, 1] pour les traitements suivants
    img = img.astype(np.float32) / 255.0

    return img
