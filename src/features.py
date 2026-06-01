"""
Module d'extraction de caractéristiques (LBP + statistiques)
=============================================================

Implémente le calcul du Local Binary Pattern (LBP) et la
construction d'un vecteur de caractéristiques combinant
l'histogramme LBP et plusieurs statistiques d'image.
"""

import cv2
import numpy as np
from scipy import stats

from .config import config


def compute_lbp_final(image):
    """
    Calcule la carte LBP (Local Binary Pattern) d'une image en niveaux de gris.

    Pour chaque pixel central, on échantillonne ``LBP_POINTS`` voisins sur
    un cercle de rayon ``LBP_RADIUS`` et on construit un code binaire
    selon le test ``voisin >= centre``. En mode ``'uniform'``, on remplace
    le code par le nombre de bits à 1 si le motif a au plus 2 transitions,
    sinon on lui attribue l'étiquette spéciale ``n_points + 1``.

    Parameters
    ----------
    image : np.ndarray
        Image en niveaux de gris (float ou uint8), de forme (H, W).

    Returns
    -------
    np.ndarray
        Carte LBP de forme (H - 2*radius, W - 2*radius), de type uint8.
        Retourne un tableau (1, 1) vide si l'image est trop petite.
    """
    h, w = image.shape
    radius = config.LBP_RADIUS
    n_points = config.LBP_POINTS

    # Cas dégénéré : image trop petite pour le voisinage circulaire
    if h <= 2 * radius or w <= 2 * radius:
        return np.zeros((1, 1), dtype=np.uint8)

    lbp = np.zeros((h - 2 * radius, w - 2 * radius), dtype=np.uint8)

    # Pré-calcul des décalages (dy, dx) des voisins sur le cercle
    angles = 2 * np.pi * np.arange(n_points) / n_points
    y_offsets = np.round(radius * np.sin(angles)).astype(int)
    x_offsets = np.round(radius * np.cos(angles)).astype(int)

    # Parcours de chaque pixel central éligible
    for i in range(radius, h - radius):
        for j in range(radius, w - radius):
            center = image[i, j]
            binary_code = 0

            # Construction du code binaire à partir des voisins
            for p in range(n_points):
                y = i + y_offsets[p]
                x = j + x_offsets[p]
                if 0 <= y < h and 0 <= x < w and image[y, x] >= center:
                    binary_code |= (1 << (n_points - p - 1))

            # Codage uniforme : compte les transitions 0<->1 dans le motif circulaire
            if config.LBP_METHOD == "uniform":
                binary_str = format(binary_code, f"0{n_points}b")
                transitions = sum(
                    binary_str[k] != binary_str[k - 1] for k in range(1, n_points)
                )
                if binary_str[0] != binary_str[-1]:
                    transitions += 1

                if transitions <= 2:
                    # Motif uniforme : valeur = nombre de 1 dans le code
                    lbp[i - radius, j - radius] = bin(binary_code).count("1")
                else:
                    # Motif non uniforme : étiquette spéciale
                    lbp[i - radius, j - radius] = n_points + 1
            else:
                lbp[i - radius, j - radius] = binary_code

    return lbp


def extract_features_final(image):
    """
    Construit le vecteur de caractéristiques final d'une image d'iris.

    Le vecteur résultant concatène :
      - l'histogramme LBP normalisé (``LBP_POINTS + 2`` bins),
      - 7 statistiques globales :
          moyenne, écart-type et médiane de l'image,
          moyenne, écart-type, skewness et kurtosis du LBP.

    Parameters
    ----------
    image : np.ndarray or None
        Image normalisée en float32 [0, 1].

    Returns
    -------
    np.ndarray
        Vecteur de caractéristiques de dimension ``LBP_POINTS + 2 + 7 = 17``.
        Renvoie un vecteur de zéros si l'image est invalide.
    """
    if image is None:
        return np.zeros(17)

    # Égalisation d'histogramme pour homogénéiser le contraste
    img_uint8 = (image * 255).astype(np.uint8)
    img_uint8 = cv2.equalizeHist(img_uint8)
    image = img_uint8.astype(np.float32) / 255.0

    # Calcul de la carte LBP
    lbp = compute_lbp_final(image)
    if lbp.size == 0:
        return np.zeros(17)

    # Histogramme LBP normalisé (distribution de probabilité)
    n_bins = config.LBP_POINTS + 2
    hist_global, _ = np.histogram(lbp.flatten(), bins=n_bins, range=(0, n_bins))
    hist_global = hist_global.astype(np.float32)
    if hist_global.sum() > 0:
        hist_global = hist_global / hist_global.sum()

    # Statistiques globales caractérisant la texture
    stats_features = [
        float(image.mean()),
        float(image.std()),
        float(np.median(image)),
        float(lbp.mean()),
        float(lbp.std()),
        float(stats.skew(lbp.flatten())) if lbp.size > 1 else 0.0,
        float(stats.kurtosis(lbp.flatten())) if lbp.size > 1 else 0.0,
    ]

    # Vecteur final = histogramme + statistiques
    return np.concatenate([hist_global, np.array(stats_features)])
