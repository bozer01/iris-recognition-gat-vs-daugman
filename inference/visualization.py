"""
Utilitaires de visualisation
=============================

Overlays de segmentation, ajustement d'ellipses sur les masques, légendes
matplotlib. Tout ce qui sert à produire les figures qualitatives.
"""

import cv2
import numpy as np
from matplotlib.lines import Line2D


# ===================================================================
#                  OVERLAYS DE SEGMENTATION
# ===================================================================
def overlay_seg(img: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Overlay simple : iris en vert, pupille en rouge."""
    ov = img.astype(np.float32).copy()
    iris = (mask == 1)
    pup = (mask == 2)
    ov[iris] = (1 - alpha) * ov[iris] + alpha * np.array([0, 255, 0], np.float32)
    ov[pup] = (1 - alpha) * ov[pup] + alpha * np.array([255, 0, 0], np.float32)
    return ov.astype(np.uint8)


def overlay_mask_soft(img_rgb: np.ndarray, mask_clean: np.ndarray,
                       iris_color=(0, 255, 0), pup_color=(255, 0, 0),
                       alpha_iris: float = 0.45, alpha_pup: float = 0.55) -> np.ndarray:
    """Overlay avec alpha pondéré par la *distance transform* — donne un
    rendu lisse, le centre de la zone étant plus opaque que les bords."""
    img = img_rgb.astype(np.float32)
    iris = (mask_clean == 1).astype(np.uint8)
    pupil = (mask_clean == 2).astype(np.uint8)

    def soft_alpha(bin_mask, base_alpha):
        if bin_mask.max() == 0:
            return np.zeros_like(bin_mask, np.float32)
        d = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 3)
        if d.max() > 0:
            d /= d.max()
        return (base_alpha * (0.5 + 0.5 * d)).astype(np.float32)

    a_iris = soft_alpha(iris, alpha_iris)
    a_pupil = soft_alpha(pupil, alpha_pup)

    out = img.copy()
    for m, a, col in [(iris, a_iris, iris_color), (pupil, a_pupil, pup_color)]:
        layer = np.zeros_like(img)
        layer[..., 0], layer[..., 1], layer[..., 2] = col
        a3 = a[..., None]
        out[m > 0] = (1 - a3[m > 0]) * out[m > 0] + a3[m > 0] * layer[m > 0]
    return np.clip(out, 0, 255).astype(np.uint8)


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Représentation 3 classes en RGB (palette fixée)."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (30, 90, 130)       # fond
    rgb[mask == 1, :] = (150, 90, 60)   # iris
    rgb[mask == 2, :] = (190, 190, 190) # pupille
    return rgb


# ===================================================================
#                  CONTOURS / ELLIPSES
# ===================================================================
def _largest_contour(bin_mask: np.ndarray):
    """Renvoie le plus grand contour externe d'un masque binaire."""
    cnts, _ = cv2.findContours(bin_mask.astype(np.uint8),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def ellipse_mask_from_class(mask: np.ndarray, class_id: int = 1) -> np.ndarray:
    """Ajuste une ellipse sur le plus grand contour de la classe donnée
    et renvoie le masque binaire (bool) correspondant."""
    binm = (mask == class_id).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(binm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros_like(mask, dtype=bool)
    cnt = max(cnts, key=cv2.contourArea)
    if len(cnt) < 5:
        return (binm > 0)
    ellipse = cv2.fitEllipse(cnt)
    M = np.zeros_like(mask, dtype=np.uint8)
    cv2.ellipse(M, ellipse, 1, thickness=-1)
    return M.astype(bool)


def draw_ellipses(mask_hw: np.ndarray, overlay_rgb: np.ndarray,
                   iris_color_bgr=(255, 0, 0), pupil_color_bgr=(255, 0, 255),
                   ell_thick: int = 2) -> np.ndarray:
    """Dessine les ellipses iris (bleue en BGR=rouge) et pupille (magenta)
    sur l'overlay fourni."""
    vis_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

    for class_id, color in [(1, iris_color_bgr), (2, pupil_color_bgr)]:
        cnt = _largest_contour(mask_hw == class_id)
        if cnt is None:
            continue
        if len(cnt) >= 5:
            cv2.ellipse(vis_bgr, cv2.fitEllipse(cnt), color, ell_thick,
                         lineType=cv2.LINE_AA)
        else:
            cv2.drawContours(vis_bgr, [cnt], -1, color, ell_thick,
                              lineType=cv2.LINE_AA)
    return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)


def add_ellipse_legend(ax):
    """Légende matplotlib courte pour les figures qualitatives."""
    handles = [
        Line2D([0], [0], color="b", lw=2, label="Ellipse iris"),
        Line2D([0], [0], color="m", lw=2, label="Ellipse pupille"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
