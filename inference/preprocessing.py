"""
Pré-traitement et post-traitement d'image
==========================================

Regroupe les utilitaires bas-niveau utilisés avant et après les
normalisations LCHU / Daugman :
  * Amélioration de contraste adaptative (CLAHE LAB).
  * Étirement adaptatif des percentiles (luminosité de la bande iris).
  * Détection de la paupière supérieure (polynôme degré 2 sur Otsu).
"""

import cv2
import numpy as np


# ===================================================================
#                  CONTRASTE & LUMINOSITÉ
# ===================================================================
def enhanced_clahe_preprocessing(img_rgb: np.ndarray, clipLimit: float = 3.0,
                                  tileGridSize=(8, 8)) -> np.ndarray:
    """CLAHE adaptatif appliqué uniquement au canal L (espace LAB).

    Si l'histogramme indique une image plutôt sombre (plus de pixels dans
    la moitié basse), on augmente le clipLimit de 50 % pour booster le
    contraste.
    """
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    hist = cv2.calcHist([l], [0], None, [256], [0, 256])
    if np.mean(hist[:128]) > np.mean(hist[128:]):
        clipLimit *= 1.5

    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def adaptive_normalization_brightness(norm_band: np.ndarray) -> np.ndarray:
    """Étire la dynamique entre les percentiles 2 et 98."""
    p2, p98 = np.percentile(norm_band, (2, 98))
    if p98 > p2:
        stretched = np.clip((norm_band - p2) / (p98 - p2) * 255, 0, 255)
    else:
        stretched = norm_band
    return stretched.astype(np.uint8)


# ===================================================================
#                  DÉTECTION PAUPIÈRE SUPÉRIEURE
# ===================================================================
def detect_upper_eyelid_mask(gray: np.ndarray, ellipse_mask: np.ndarray,
                              outlier_thresh: float = 3.0,
                              top_frac: float | None = None) -> np.ndarray:
    """Détecte la zone d'occlusion par la paupière supérieure.

    Étapes :
      1. Seuil Otsu inverse sur le niveau de gris (favorise les pixels sombres).
      2. Restriction à l'ellipse iris fournie.
      3. Sélection des pixels dans le tiers supérieur de l'ellipse.
      4. Élimination des outliers (médiane absolue déviante).
      5. Ajustement polynomial de degré 2 (parabole).
      6. Tous les pixels au-dessus de cette parabole sont marqués comme paupière.

    Returns
    -------
    np.ndarray
        Masque binaire ``uint8`` (255 = paupière, 0 = visible).
    """
    h, w = gray.shape
    _, bin_thresh = cv2.threshold(gray, 0, 255,
                                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    masked = cv2.bitwise_and(bin_thresh, bin_thresh,
                              mask=ellipse_mask.astype(np.uint8))
    ys, xs = np.nonzero(masked)
    if len(xs) < 30:
        return np.zeros_like(gray, dtype=np.uint8)

    _, y_el, _, h_el = cv2.boundingRect(ellipse_mask.astype(np.uint8))
    if top_frac is None:
        top_frac = min(0.05 + 0.001 * h_el, 0.20)
    top_thresh = y_el + int(top_frac * h_el)

    eyelid_mask = np.zeros_like(gray, dtype=np.uint8)
    cond = ys < top_thresh
    if np.sum(cond) < 10:
        return eyelid_mask

    x_fit, y_fit = xs[cond], ys[cond]
    med_y = np.median(y_fit)
    dev = np.abs(y_fit - med_y)
    mad = np.median(dev)
    valid = dev < (outlier_thresh * (mad if mad > 0 else 1.0))
    x_fit, y_fit = x_fit[valid], y_fit[valid]

    if len(x_fit) >= 10:
        coeffs = np.polyfit(x_fit, y_fit, deg=2)
        poly = np.poly1d(coeffs)
        for x in range(w):
            y_poly = int(poly(x))
            if 0 <= y_poly < h:
                eyelid_mask[:y_poly, x] = 255
    return eyelid_mask
