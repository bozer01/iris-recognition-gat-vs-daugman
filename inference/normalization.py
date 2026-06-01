"""
Normalisations : LCHU (adaptative) et Daugman (rubber sheet)
=============================================================

Ce module fournit les deux modes de normalisation de l'iris :

  * **LCHU** : à partir des deux anneaux extrêmes (inner / outer)
    extraits des landmarks GAT, on construit un champ ``(u, v)`` sur le
    domaine iris, puis on échantillonne l'image dans l'espace
    ``(u, v) → (x, y)`` pour obtenir un rectangle ``Hn × Wn``.
  * **Daugman** : modèle classique *rubber sheet* basé uniquement sur
    deux cercles ajustés (pupille, iris).
"""

import cv2
import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from .preprocessing import enhanced_clahe_preprocessing, adaptive_normalization_brightness


# ===================================================================
#                    UTILITAIRES LCHU
# ===================================================================
def _order_ring(pts: np.ndarray) -> np.ndarray:
    """Trie les points d'un anneau par angle croissant autour de leur centroïde."""
    pts = np.asarray(pts, dtype=np.float32)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


def lchu_solve_uv_safe(domain_mask: np.ndarray, inner_xy: np.ndarray,
                        outer_xy: np.ndarray):
    """
    Calcule les champs ``u`` (angulaire) et ``v`` (radial) sur le domaine
    iris à partir des deux anneaux extrêmes.

    Pour chaque pixel ``(x, y)`` du masque :
      * ``u`` = (indice angulaire / N), avec N = taille des anneaux,
      * ``v`` = position radiale normalisée entre l'anneau inner et outer.

    Returns
    -------
    (np.ndarray, np.ndarray)
        Deux cartes float32 de la taille de ``domain_mask`` (NaN en dehors).
    """
    H, W = domain_mask.shape
    inner = _order_ring(inner_xy)
    outer = _order_ring(outer_xy)
    N = int(min(len(inner), len(outer)))
    if N < 4:
        raise ValueError("Anneaux insuffisants pour LCHU")
    inner, outer = inner[:N], outer[:N]

    center = inner.mean(axis=0)
    u_img = np.full((H, W), np.nan, np.float32)
    v_img = np.full((H, W), np.nan, np.float32)

    ys, xs = np.nonzero(domain_mask)
    ang = (np.arctan2(ys - center[1], xs - center[0]) + 2 * np.pi) % (2 * np.pi)
    k = (ang / (2 * np.pi) * N).astype(np.int32) % N

    p0 = inner[k]
    p1 = outer[k]
    c = center[None, :]
    p = np.stack([xs, ys], axis=1)

    r_p = np.linalg.norm(p - c, axis=1)
    r_in = np.linalg.norm(p0 - c, axis=1)
    r_out = np.linalg.norm(p1 - c, axis=1)

    denom = (r_out - r_in)
    denom[denom < 1e-6] = 1e-6
    v = np.clip((r_p - r_in) / denom, 0.0, 1.0)
    u = k.astype(np.float32) / float(N)

    u_img[ys, xs] = u
    v_img[ys, xs] = v.astype(np.float32)
    return u_img, v_img


def _idw_map(uv, xs, ys, query, k: int = 8, p: float = 2.0, eps: float = 1e-6):
    """Interpolation par distance inverse pondérée (repli si griddata échoue)."""
    tree = cKDTree(uv)
    d, idx = tree.query(query, k=min(k, len(uv)))
    w = 1.0 / (d + eps) ** p
    w /= w.sum(axis=1, keepdims=True)
    return np.sum(w * xs[idx], axis=1), np.sum(w * ys[idx], axis=1)


def lchu_warp_image(img_rgb: np.ndarray, u_img: np.ndarray, v_img: np.ndarray,
                     Hn: int = 64, Wn: int = 512,
                     domain_mask: np.ndarray | None = None) -> np.ndarray:
    """Échantillonne l'image RGB selon la grille ``(u, v)`` régulière.

    Génère un rectangle ``Hn × Wn × 3`` représentant l'iris déroulé.
    """
    if domain_mask is None:
        domain_mask = ~np.isnan(u_img) & ~np.isnan(v_img)
    else:
        domain_mask = domain_mask & ~np.isnan(u_img) & ~np.isnan(v_img)

    ys, xs = np.nonzero(domain_mask)
    uv = np.stack([u_img[ys, xs], v_img[ys, xs]], axis=1)

    # Élimination des doublons (sinon griddata se plaint)
    _, idx_uniq = np.unique(np.round(uv, 5), axis=0, return_index=True)
    uv = uv[idx_uniq]
    xs = xs[idx_uniq].astype(np.float32)
    ys = ys[idx_uniq].astype(np.float32)

    # Grille régulière dans l'espace (u, v)
    grid_u = np.linspace(0, 1, Wn, endpoint=False)
    grid_v = np.linspace(0, 1, Hn)
    UU, VV = np.meshgrid(grid_u, grid_v)
    query = np.stack([UU.ravel(), VV.ravel()], axis=1)

    try:
        X = griddata(uv, xs, query, method="linear")
        Y = griddata(uv, ys, query, method="linear")
        bad = np.isnan(X) | np.isnan(Y)
        if bad.any():  # repli "nearest" sur les pixels en bord
            Xn = griddata(uv, xs, query, method="nearest")
            Yn = griddata(uv, ys, query, method="nearest")
            X[bad], Y[bad] = Xn[bad], Yn[bad]
    except Exception:
        X, Y = _idw_map(uv, xs, ys, query, k=8, p=2.0)

    X = X.reshape(Hn, Wn).astype(np.float32)
    Y = Y.reshape(Hn, Wn).astype(np.float32)
    return cv2.remap(img_rgb, X, Y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT101)


def improved_lchu_warp(img_rgb: np.ndarray, u_img: np.ndarray, v_img: np.ndarray,
                        Hn: int = 64, Wn: int = 512,
                        domain_mask: np.ndarray | None = None) -> np.ndarray:
    """Pipeline complet : CLAHE → warp LCHU → étirement → filtre bilatéral."""
    img_enhanced = enhanced_clahe_preprocessing(img_rgb)
    norm_raw = lchu_warp_image(img_enhanced, u_img, v_img, Hn, Wn, domain_mask)
    norm_adj = adaptive_normalization_brightness(norm_raw)
    return cv2.bilateralFilter(norm_adj, 5, 50, 50)


# ===================================================================
#                  MÉTRIQUES DE QUALITÉ LCHU
# ===================================================================
def lchu_diag(u_img: np.ndarray, v_img: np.ndarray, mask_bool: np.ndarray):
    """Diagnostiques de qualité du champ (u, v).

    Retourne :
      - ``orthogonality`` : moyenne de |∇u · ∇v| (idéalement proche de 0),
      - ``smoothness_u`` : moyenne de |Δu| (idéalement faible),
      - ``smoothness_v`` : moyenne de |Δv|.
    """
    def grad_xy(t):
        gx = np.zeros_like(t, dtype=np.float32)
        gy = np.zeros_like(t, dtype=np.float32)
        gx[:, 1:-1] = 0.5 * (t[:, 2:] - t[:, :-2])
        gy[1:-1, :] = 0.5 * (t[2:, :] - t[:-2, :])
        return gx, gy

    def laplace(t):
        L = np.zeros_like(t, dtype=np.float32)
        L[1:-1, 1:-1] = (t[1:-1, 2:] + t[1:-1, :-2] +
                          t[2:, 1:-1] + t[:-2, 1:-1] - 4 * t[1:-1, 1:-1])
        return np.abs(L)

    gx_u, gy_u = grad_xy(u_img)
    gx_v, gy_v = grad_xy(v_img)
    dot = np.abs(gx_u * gx_v + gy_u * gy_v)
    Lu, Lv = laplace(u_img), laplace(v_img)
    m = mask_bool.astype(bool) & np.isfinite(dot) & np.isfinite(Lu) & np.isfinite(Lv)
    if m.sum() == 0:
        return 0.0, 0.0, 0.0
    return float(dot[m].mean()), float(Lu[m].mean()), float(Lv[m].mean())


def add_quality_metrics(u_img: np.ndarray, v_img: np.ndarray,
                         mask_domain: np.ndarray) -> dict:
    """Pack des métriques `lchu_diag` + uniformité (CV) en un dict."""
    ortho, su, sv = lchu_diag(u_img, v_img, mask_domain)
    valid_u = u_img[mask_domain]
    valid_v = v_img[mask_domain]
    return {
        "orthogonality": ortho,
        "smoothness_u": su,
        "smoothness_v": sv,
        "uniformity_u": np.std(valid_u) / (np.mean(valid_u) + 1e-6),
        "uniformity_v": np.std(valid_v) / (np.mean(valid_v) + 1e-6),
    }


# ===================================================================
#                   DAUGMAN (rubber sheet classique)
# ===================================================================
def normalize_rubber_sheet(img: np.ndarray, iris_mask: np.ndarray,
                            pupil_mask: np.ndarray,
                            radial_res: int = 64, angular_res: int = 512,
                            verbose: bool = False) -> np.ndarray:
    """
    Normalisation Daugman classique.

    Ajuste un cercle moyen sur les contours pupille et iris, puis
    échantillonne l'image entre les deux le long de rayons réguliers.
    Utilise une interpolation bilinéaire pour chaque pixel cible.
    """
    H, W = iris_mask.shape
    iris_u8 = iris_mask.astype(np.uint8)
    pupil_u8 = pupil_mask.astype(np.uint8)

    cntI, _ = cv2.findContours(iris_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cntP, _ = cv2.findContours(pupil_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cntI or not cntP:
        if verbose:
            print("  -> Contours iris ou pupille non trouvés")
        return np.zeros((radial_res, angular_res, 3), np.uint8)

    cnt_iris = max(cntI, key=cv2.contourArea)
    cnt_pupil = max(cntP, key=cv2.contourArea)

    # Centroïde de l'iris (moment, sinon moyenne du contour)
    M = cv2.moments(iris_u8)
    if M["m00"] > 0:
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
    else:
        m = cnt_iris[:, 0, :].mean(axis=0)
        cx, cy = float(m[0]), float(m[1])

    iris_r = np.hypot(cnt_iris[:, 0, 0] - cx, cnt_iris[:, 0, 1] - cy)
    pupil_r = np.hypot(cnt_pupil[:, 0, 0] - cx, cnt_pupil[:, 0, 1] - cy)
    ri, rp = float(np.mean(iris_r)), float(np.mean(pupil_r))

    if verbose:
        print(f"  -> Centre: ({cx:.1f}, {cy:.1f}), R iris={ri:.1f}, R pupille={rp:.1f}")

    if ri <= rp or ri < 1 or rp < 1:
        if verbose:
            print(f"  -> Rayons invalides: iris={ri:.1f}, pupille={rp:.1f}")
        return np.zeros((radial_res, angular_res, 3), np.uint8)

    # Échantillonnage bilinéaire le long des rayons
    norm = np.zeros((radial_res, angular_res, 3), dtype=np.uint8)
    thetas = np.linspace(0.0, 2 * np.pi, angular_res, endpoint=False)

    for i, r_frac in enumerate(np.linspace(0, 1, radial_res)):
        r = rp + r_frac * (ri - rp)
        xs = cx + r * np.cos(thetas)
        ys = cy + r * np.sin(thetas)
        x0 = np.floor(xs).astype(np.int32)
        y0 = np.floor(ys).astype(np.int32)
        dx, dy = xs - x0, ys - y0

        valid = (x0 >= 0) & (x0 < W - 1) & (y0 >= 0) & (y0 < H - 1)
        line = np.zeros((angular_res, 3), dtype=np.uint8)
        if np.any(valid):
            Ia = img[y0[valid],     x0[valid]]
            Ib = img[y0[valid],     x0[valid] + 1]
            Ic = img[y0[valid] + 1, x0[valid]]
            Id = img[y0[valid] + 1, x0[valid] + 1]
            wa = (1 - dx[valid]) * (1 - dy[valid])
            wb = dx[valid] * (1 - dy[valid])
            wc = (1 - dx[valid]) * dy[valid]
            wd = dx[valid] * dy[valid]
            line[valid] = (Ia * wa[:, None] + Ib * wb[:, None] +
                            Ic * wc[:, None] + Id * wd[:, None]).astype(np.uint8)
        norm[i] = line

    return norm
