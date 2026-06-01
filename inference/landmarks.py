"""
Manipulation et réorganisation des landmarks
=============================================

Une fois que le GAT a produit ses 512 landmarks bruts, on les organise
en 8 anneaux concentriques de 64 points pour pouvoir construire la
grille LCHU. Ce module fournit :

  * :func:`filter_landmarks_in_iris_only` — ne garde que les landmarks
    dans le masque iris prédit.
  * :func:`reorganize_landmarks_into_rings` — projette les landmarks
    bruts sur une grille polaire régulière.
  * Fonctions de repli basées sur les contours en cas d'échec.
"""

import cv2
import numpy as np


# ===================================================================
#                    FILTRAGE ET CRÉATION DE BASE
# ===================================================================
def filter_landmarks_in_iris_only(landmarks: np.ndarray, mask_pred: np.ndarray):
    """Renvoie les landmarks dont la position tombe dans le masque iris (=1)."""
    valid_idx, valid_pts = [], []
    H, W = mask_pred.shape
    for i, (x, y) in enumerate(landmarks):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < W and 0 <= yi < H and mask_pred[yi, xi] == 1:
            valid_idx.append(i)
            valid_pts.append([x, y])
    return np.asarray(valid_pts, dtype=np.float32), valid_idx


def create_regular_circle(center: np.ndarray, radius: float,
                          n_points: int) -> np.ndarray:
    """Cercle régulier de ``n_points`` échantillons sur 2π."""
    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    x = center[0] + radius * np.cos(angles)
    y = center[1] + radius * np.sin(angles)
    return np.stack([x, y], axis=1)


# ===================================================================
#                    EXTRACTION ET ÉCHANTILLONNAGE
# ===================================================================
def resample_contour(mask: np.ndarray, n_points: int = 64,
                      mask_value: int = 1) -> np.ndarray:
    """Échantillonne uniformément (en arc-length) le plus grand contour."""
    mask_bin = (mask == mask_value).astype(np.uint8)
    cnts, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError(f"Aucun contour trouvé pour valeur {mask_value}")
    contour = max(cnts, key=cv2.contourArea)[:, 0, :]

    # Tri angulaire autour du centroïde
    center = contour.mean(axis=0)
    angles = np.arctan2(contour[:, 1] - center[1], contour[:, 0] - center[0])
    contour = contour[np.argsort(angles)]

    # Échantillonnage uniforme par cumul des longueurs
    contour = np.vstack([contour, contour[0:1]])
    dists = np.cumsum(np.linalg.norm(np.diff(contour, axis=0), axis=1))
    dists = np.insert(dists, 0, 0)
    even_dists = np.linspace(0, dists[-1], n_points, endpoint=False)
    x_new = np.interp(even_dists, dists, contour[:, 0])
    y_new = np.interp(even_dists, dists, contour[:, 1])
    return np.stack([x_new, y_new], axis=1)


def interpolate_rings_between_contours(contour_inner: np.ndarray,
                                        contour_outer: np.ndarray,
                                        n_rings: int = 8) -> np.ndarray:
    """Crée ``n_rings`` anneaux en interpolant linéairement entre deux contours."""
    rings = []
    for r in range(n_rings):
        alpha = r / (n_rings - 1)
        rings.append((1 - alpha) * contour_inner + alpha * contour_outer)
    return np.vstack(rings)


# ===================================================================
#                    RÉORGANISATION DES LANDMARKS
# ===================================================================
def reorganize_ring_points(ring_landmarks: np.ndarray, center: np.ndarray,
                            target_radius: float, n_pts_per_ring: int) -> np.ndarray:
    """Rééchantillonne un anneau de landmarks à pas angulaire constant
    et impose le rayon cible."""
    diff = ring_landmarks - center
    angles = np.arctan2(diff[:, 1], diff[:, 0])
    sorted_idx = np.argsort(angles)
    angles_sorted = angles[sorted_idx]
    landmarks_sorted = ring_landmarks[sorted_idx]

    # Triple répétition pour éviter les discontinuités à ±π
    angles_ext = np.concatenate([angles_sorted - 2 * np.pi,
                                   angles_sorted,
                                   angles_sorted + 2 * np.pi])
    landmarks_ext = np.concatenate([landmarks_sorted] * 3)

    target_angles = np.linspace(0, 2 * np.pi, n_pts_per_ring, endpoint=False)
    x_interp = np.interp(target_angles, angles_ext, landmarks_ext[:, 0])
    y_interp = np.interp(target_angles, angles_ext, landmarks_ext[:, 1])

    interpolated = np.stack([x_interp, y_interp], axis=1)
    diff_interp = interpolated - center
    current_radii = np.sqrt(diff_interp[:, 0] ** 2 + diff_interp[:, 1] ** 2)
    scale = target_radius / (current_radii + 1e-6)
    return center + diff_interp * scale[:, None]


def reorganize_landmarks_into_rings(landmarks_valid: np.ndarray,
                                     mask_pred: np.ndarray,
                                     n_rings: int = 8,
                                     n_pts_per_ring: int = 64) -> np.ndarray:
    """
    Projette des landmarks bruts sur une grille polaire régulière de
    ``n_rings × n_pts_per_ring`` points.

    Si on dispose d'assez de landmarks valides, on les assigne aux
    anneaux par binning radial puis on rééchantillonne chaque anneau
    angulairement. Sinon, on bascule sur un repli basé sur les contours.
    """
    if len(landmarks_valid) < 20:
        return fallback_to_contours(mask_pred, n_rings, n_pts_per_ring)

    center = landmarks_valid.mean(axis=0)
    diff = landmarks_valid - center
    radii = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2)

    # Définition des rayons cibles à partir des percentiles
    r_min, r_max = np.percentile(radii, [10, 90])
    ring_radii = np.linspace(r_min, r_max, n_rings)

    # Assignation de chaque landmark à l'anneau le plus proche
    assignment = np.array([np.argmin(np.abs(ring_radii - r)) for r in radii])

    organized = []
    for ring_idx in range(n_rings):
        ring_mask = (assignment == ring_idx)
        ring_landmarks = landmarks_valid[ring_mask]
        if len(ring_landmarks) < 3:
            ring_points = create_regular_circle(center, ring_radii[ring_idx],
                                                  n_pts_per_ring)
        else:
            ring_points = reorganize_ring_points(ring_landmarks, center,
                                                   ring_radii[ring_idx],
                                                   n_pts_per_ring)
        organized.append(ring_points)
    return np.vstack(organized)


def fallback_to_contours(mask_pred: np.ndarray, n_rings: int,
                          n_pts_per_ring: int) -> np.ndarray:
    """Repli basé sur les contours pupille/iris quand on n'a pas assez
    de landmarks GAT valides. Dernier repli : cercles concentriques au
    centre de l'image."""
    try:
        c_pup = resample_contour(mask_pred, n_points=n_pts_per_ring, mask_value=2)
        c_iris = resample_contour(mask_pred, n_points=n_pts_per_ring, mask_value=1)
        return interpolate_rings_between_contours(c_pup, c_iris, n_rings)
    except Exception:
        H, W = mask_pred.shape
        center = np.array([W // 2, H // 2])
        radii = np.linspace(20, min(W, H) // 3, n_rings)
        return np.vstack([
            create_regular_circle(center, r, n_pts_per_ring) for r in radii
        ])
