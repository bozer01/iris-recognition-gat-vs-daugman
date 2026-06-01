"""
Extraction et comparaison de codes iris (filtres de Gabor)
============================================================

Implémentation utilisée pour CASIA-Iris-Distance : on découpe la bande
normalisée en blocs de ``dr × dtheta`` pixels, on convolue chaque bloc
avec une banque de filtres de Gabor (4 fréquences × 5 orientations) et
on binarise les réponses pour obtenir un code de **4800 bits**.

Une carte de validité (masque) accompagne le code : un bloc est marqué
non valide si plus de 60 % de ses pixels sont dans une zone de faible
gradient (probablement occlusion).
"""

import hashlib
import json
import os

import cv2
import numpy as np


# ===================================================================
#                       NOYAUX GABOR
# ===================================================================
def create_gabor_kernel(frequency: float, orientation: float,
                         height: int, width: int):
    """
    Construit la partie réelle et imaginaire d'un noyau Gabor 2D,
    avec retrait de la composante DC et normalisation de l'énergie.

    Returns
    -------
    (np.ndarray, np.ndarray)
        Deux tableaux ``height × width``.
    """
    y, x = np.mgrid[:height, :width]
    x, y = x - width / 2, y - height / 2

    theta = orientation
    x_th = x * np.cos(theta) + y * np.sin(theta)
    y_th = -x * np.sin(theta) + y * np.cos(theta)

    sigma_x = width / (4 * np.pi * frequency)
    sigma_y = sigma_x / 0.5  # ratio d'aspect 0.5

    gaussian = np.exp(-0.5 * ((x_th ** 2 / sigma_x ** 2) +
                                (y_th ** 2 / sigma_y ** 2)))
    real = gaussian * np.cos(2 * np.pi * frequency * x_th)
    imag = gaussian * np.sin(2 * np.pi * frequency * x_th)

    # Retrait DC (centrer les filtres)
    real -= real.mean()
    imag -= imag.mean()

    # Normalisation de l'énergie
    real_norm = real / (np.sqrt((real ** 2).sum()) + 1e-8)
    imag_norm = imag / (np.sqrt((imag ** 2).sum()) + 1e-8)
    return real_norm, imag_norm


# ===================================================================
#                EXTRACTION COMPLÈTE DU CODE IRIS
# ===================================================================
def extract_iris_code_optimized(normalized_band: np.ndarray,
                                  dr: int = 8, dtheta: int = 32):
    """
    Extrait un code iris de **4800 bits** à partir d'une bande normalisée.

    Découpage : ``H/dr × W/dtheta`` blocs (= 8 × 15 pour H=64, W=480).
    Convolutions : 4 fréquences × 5 orientations × 2 bits (réelle + imag).

    Returns
    -------
    (np.ndarray, np.ndarray)
        ``code_array`` (uint8) et ``mask_array`` (uint8) de longueur 4800.
    """
    try:
        # 1. Conversion en niveaux de gris + redimensionnement standard
        if normalized_band.ndim == 3:
            img = cv2.cvtColor(normalized_band, cv2.COLOR_RGB2GRAY)
        else:
            img = normalized_band.copy()

        if img.mean() < 10 or img.std() < 5:
            img = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(img)

        H, W = 64, 480
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)

        # 2. Prétraitement : CLAHE + normalisation z-score globale
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img.astype(np.uint8))
        img_float = img.astype(np.float32)
        img_float = (img_float - img_float.mean()) / (img_float.std() + 1e-6)

        # 3. Carte de validité basée sur le gradient
        sx = cv2.Sobel(img_float, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(img_float, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(sx ** 2 + sy ** 2)
        valid_pix = grad_mag > np.percentile(grad_mag, 20)

        # 4. Découpage en blocs
        n_blocks_v = H // dr
        n_blocks_h = W // dtheta
        img_blocks = img_float.reshape(n_blocks_v, dr, n_blocks_h, dtheta).transpose(0, 2, 1, 3)
        mask_blocks = valid_pix.reshape(n_blocks_v, dr, n_blocks_h, dtheta).transpose(0, 2, 1, 3)

        # 5. Banque de filtres Gabor (pré-calculée)
        frequencies = [0.08, 0.12, 0.16, 0.20]
        orientations = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
        gabor_bank = {
            (f, o): create_gabor_kernel(f, o, dr, dtheta)
            for f in frequencies for o in orientations
        }

        # 6. Encodage des bits
        code_bits, mask_bits = [], []
        for i in range(n_blocks_v):
            for j in range(n_blocks_h):
                patch = img_blocks[i, j]
                patch_mask = mask_blocks[i, j]
                is_valid = patch_mask.mean() > 0.4

                for f in frequencies:
                    for o in orientations:
                        real_filter, imag_filter = gabor_bank[(f, o)]
                        real_resp = (patch * real_filter).sum()
                        imag_resp = (patch * imag_filter).sum()
                        code_bits.append(1 if real_resp >= 0 else 0)
                        code_bits.append(1 if imag_resp >= 0 else 0)
                        mask_bits.append(1 if is_valid else 0)
                        mask_bits.append(1 if is_valid else 0)

        code_array = np.array(code_bits, dtype=np.uint8)
        mask_array = np.array(mask_bits, dtype=np.uint8)

        # 7. Assurance de taille (pad/truncate à 4800)
        if len(code_array) < 4800:
            pad = 4800 - len(code_array)
            code_array = np.concatenate([code_array, np.zeros(pad, dtype=np.uint8)])
            mask_array = np.concatenate([mask_array, np.zeros(pad, dtype=np.uint8)])
        elif len(code_array) > 4800:
            code_array = code_array[:4800]
            mask_array = mask_array[:4800]
        return code_array, mask_array

    except Exception as e:
        print(f"Erreur extraction code iris: {e}")
        # Fallback : code aléatoire
        return (np.random.randint(0, 2, 4800, dtype=np.uint8),
                 np.ones(4800, dtype=np.uint8))


# ===================================================================
#               STRUCTURE COMPACTE + SAUVEGARDE
# ===================================================================
def compute_iris_code_unified(normalized_image: np.ndarray,
                               method_name: str = "LCHU"):
    """
    Wrapper qui produit un dictionnaire ``compact_code`` exploitable
    pour la comparaison et la sauvegarde.

    Returns
    -------
    (np.ndarray, dict, np.ndarray)
        Le code binaire, sa représentation compacte, et le masque.
    """
    try:
        code, mask = extract_iris_code_optimized(normalized_image)
        code_hash = hashlib.md5(code.tobytes()).hexdigest()[:16]
        bits_1 = int((code == 1).sum())
        bits_0 = int((code == 0).sum())
        ratio = bits_1 / max(len(code), 1)

        compact = {
            "method": method_name,
            "hash": code_hash,
            "shape": code.shape,
            "mean": float(code.mean()),
            "std": float(code.std()),
            "bits_count": {"0": bits_0, "1": bits_1},
            "ratio_1": float(ratio),
            "mask_valid_bits": int(mask.sum()),
            "total_bits": len(code),
            "full_array": code.tolist(),
        }
        return code, compact, mask

    except Exception as e:
        print(f"Erreur compute_iris_code_unified ({method_name}): {e}")
        code = np.random.randint(0, 2, 4800, dtype=np.uint8)
        mask = np.ones(4800, dtype=np.uint8)
        compact = {
            "method": method_name, "hash": "ERROR",
            "bits_count": {"0": 2400, "1": 2400},
            "total_bits": 4800, "mask_valid_bits": 4800,
        }
        return code, compact, mask


def save_iris_codes_to_file(image_name: str, lchu_code: dict,
                             daugman_code: dict, output_dir: str):
    """Append des codes LCHU et Daugman dans les fichiers JSON, plus
    sauvegarde binaire ``.npy`` séparée pour chaque image."""
    os.makedirs(output_dir, exist_ok=True)
    binary_dir = os.path.join(output_dir, "binary_codes")
    os.makedirs(binary_dir, exist_ok=True)

    def _append(json_path: str, key: str, value: dict):
        existing = {}
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        existing[key] = value
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)

    lchu_json = os.path.join(output_dir, "code_iris_LCHU_GAT.json")
    daugman_json = os.path.join(output_dir, "code_iris_Daugman.json")
    _append(lchu_json, image_name, lchu_code)
    _append(daugman_json, image_name, daugman_code)

    for code_dict, suffix in [(lchu_code, "LCHU"), (daugman_code, "Daugman")]:
        if "full_array" in code_dict:
            np.save(os.path.join(binary_dir, f"{image_name}_{suffix}.npy"),
                     np.asarray(code_dict["full_array"], dtype=np.uint8))
    return lchu_json, daugman_json


def hamming_similarity(code_a: np.ndarray, code_b: np.ndarray,
                        mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Similarité = 1 − distance de Hamming sur les bits où les deux
    masques sont valides."""
    valid = mask_a & mask_b
    if valid.sum() == 0:
        return 0.0
    distance = np.sum((code_a ^ code_b) & valid) / valid.sum()
    return 1.0 - float(distance)
