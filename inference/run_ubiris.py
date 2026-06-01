"""
Pipeline d'inférence UBIRIS.v2
================================

Variante "in-the-wild" plus simple que CASIA : pas d'extraction de code
iris Gabor — on se contente d'afficher la visualisation 2×4 panneaux
(image, masques, anneaux, normalisations LCHU et Daugman).

Adapter les chemins dans ``inference/config.py::UBIRIS_CONFIG`` avant de
lancer le script.
"""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import DEVICE, NORMALIZED_HEIGHT, NORMALIZED_WIDTH, UBIRIS_CONFIG
from .datasets import UbirisDataset
from .landmarks import (
    filter_landmarks_in_iris_only,
    interpolate_rings_between_contours,
    reorganize_landmarks_into_rings,
    resample_contour,
)
from .model import IrisMorphNetUbiris
from .normalization import (
    add_quality_metrics,
    improved_lchu_warp,
    lchu_solve_uv_safe,
    normalize_rubber_sheet,
)
from .preprocessing import (
    adaptive_normalization_brightness,
    detect_upper_eyelid_mask,
    enhanced_clahe_preprocessing,
)
from .visualization import (
    add_ellipse_legend,
    draw_ellipses,
    ellipse_mask_from_class,
    mask_to_rgb,
    overlay_mask_soft,
    overlay_seg,
)


N_RINGS = 8
N_PTS_PER_RING = 64


def process_single_image(model, sample, idx: int):
    """Traite une image UBIRIS et affiche la grille 2×4."""
    img_t, _mask_gt, _cont, _lmk_gt = sample
    img_tensor = img_t.unsqueeze(0).to(DEVICE)

    # Image RGB pour visualisation (canal iris_edge ignoré)
    img_rgb = img_t[:3].numpy().transpose(1, 2, 0)
    img_rgb = np.clip(img_rgb * 255, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    with torch.no_grad():
        seg, _, lmk_pred, _, _ = model(img_tensor, apply_geometric_postprocess=False)
        lmk_pred = lmk_pred[0].cpu().numpy()
        mask_pred = torch.argmax(seg[0], 0).cpu().numpy()

    # Filtrer landmarks dans le masque iris
    lmk_valid, _ = filter_landmarks_in_iris_only(lmk_pred, mask_pred)
    print(f"[{idx}] Landmarks valides: {lmk_valid.shape[0]} / {len(lmk_pred)}")

    # Nettoyage du masque
    iris_raw = (mask_pred == 1)
    ellipse_bool = ellipse_mask_from_class(mask_pred, class_id=1)
    eyelid_up = detect_upper_eyelid_mask(gray, (ellipse_bool.astype(np.uint8) * 255))
    iris_dom = iris_raw & ellipse_bool & ~eyelid_up.astype(bool)
    pup_keep = (mask_pred == 2) & ellipse_bool

    mask_clean = np.zeros_like(mask_pred, dtype=np.uint8)
    mask_clean[iris_dom] = 1
    mask_clean[pup_keep] = 2
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, k3)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, k3)

    # Réorganisation en anneaux
    try:
        lmk_organized = reorganize_landmarks_into_rings(
            lmk_valid, mask_pred, n_rings=N_RINGS, n_pts_per_ring=N_PTS_PER_RING
        )
        print(f"[{idx}] Landmarks réorganisés: {lmk_organized.shape}")
    except Exception as e:
        print(f"[{idx}] Réorg. échouée ({e}), fallback contours")
        c_pup = resample_contour(mask_clean, n_points=N_PTS_PER_RING, mask_value=2)
        c_iris = resample_contour(mask_clean, n_points=N_PTS_PER_RING, mask_value=1)
        lmk_organized = interpolate_rings_between_contours(c_pup, c_iris, N_RINGS)

    inner_ring = lmk_organized[:N_PTS_PER_RING]
    outer_ring = lmk_organized[(N_RINGS - 2) * N_PTS_PER_RING:(N_RINGS - 1) * N_PTS_PER_RING]

    # LCHU
    try:
        u_img, v_img = lchu_solve_uv_safe(
            domain_mask=(mask_clean == 1),
            inner_xy=inner_ring.astype(np.float32),
            outer_xy=outer_ring.astype(np.float32),
        )
        q = add_quality_metrics(u_img, v_img, (mask_clean == 1))
        print(f"[{idx}] LCHU ortho={q['orthogonality']:.3e} "
               f"|Δu|={q['smoothness_u']:.3e} |Δv|={q['smoothness_v']:.3e}")
        norm_lchu = improved_lchu_warp(
            img_rgb, u_img, v_img,
            Hn=NORMALIZED_HEIGHT, Wn=NORMALIZED_WIDTH,
            domain_mask=(mask_clean == 1),
        )
    except Exception as e:
        print(f"[{idx}] LCHU échec: {e}")
        norm_lchu = np.zeros((NORMALIZED_HEIGHT, NORMALIZED_WIDTH, 3), np.uint8)

    # Daugman + amélioration
    try:
        iris_bin = (mask_clean == 1).astype(np.uint8)
        pupil_bin = (mask_clean == 2).astype(np.uint8)
        norm_rs = normalize_rubber_sheet(
            img_rgb, iris_bin, pupil_bin,
            radial_res=NORMALIZED_HEIGHT, angular_res=NORMALIZED_WIDTH,
        )
        norm_rs = enhanced_clahe_preprocessing(norm_rs)
        norm_rs = adaptive_normalization_brightness(norm_rs)
        norm_rs = cv2.bilateralFilter(norm_rs, 5, 50, 50)
    except Exception as e:
        print(f"[{idx}] Daugman échec: {e}")
        norm_rs = np.zeros((NORMALIZED_HEIGHT, NORMALIZED_WIDTH, 3), np.uint8)

    _plot_panels_2x4(img_rgb, mask_pred, mask_clean, lmk_valid,
                      lmk_organized, inner_ring, outer_ring,
                      norm_lchu, norm_rs)


# ===================================================================
#                  VISUALISATION 2 × 4 (UBIRIS)
# ===================================================================
def _plot_panels_2x4(img_rgb, mask_pred, mask_clean, lmk_valid,
                       lmk_organized, inner_ring, outer_ring,
                       norm_lchu, norm_rs):
    plt.figure(figsize=(20, 10))

    ax = plt.subplot(2, 4, 1); ax.set_title("1) Image originale")
    ax.imshow(img_rgb); ax.axis("off")

    ax = plt.subplot(2, 4, 2); ax.set_title("2) Masque prédit")
    ax.imshow(mask_to_rgb(mask_pred)); ax.axis("off")

    ax = plt.subplot(2, 4, 3); ax.set_title("3) Overlay prédiction")
    ax.imshow(draw_ellipses(mask_pred, overlay_seg(img_rgb, mask_pred, 0.55)))
    ax.axis("off"); add_ellipse_legend(ax)

    ax = plt.subplot(2, 4, 4); ax.set_title("4) Landmarks GAT (filtrés)")
    ax.imshow(img_rgb)
    if len(lmk_valid) > 0:
        ax.scatter(lmk_valid[:, 0], lmk_valid[:, 1], c="cyan", s=10,
                    marker="x", label="LMK GAT")
        ax.legend(loc="lower right", fontsize=7)
    ax.axis("off")

    ax = plt.subplot(2, 4, 5); ax.set_title("5) Masque nettoyé")
    ax.imshow(draw_ellipses(mask_clean, overlay_mask_soft(img_rgb, mask_clean)))
    ax.axis("off"); add_ellipse_legend(ax)

    ax = plt.subplot(2, 4, 6); ax.set_title("6) Anneaux réorganisés")
    ax.imshow(img_rgb)
    for r in range(N_RINGS):
        ring = lmk_organized[r * N_PTS_PER_RING:(r + 1) * N_PTS_PER_RING]
        ax.scatter(ring[:, 0], ring[:, 1],
                    c=[plt.cm.viridis(r / N_RINGS)], s=8, marker="o")
    ax.scatter(inner_ring[:, 0], inner_ring[:, 1], c="orange", s=15,
                marker="s", edgecolor="black", label="Anneau interne")
    ax.scatter(outer_ring[:, 0], outer_ring[:, 1], c="magenta", s=15,
                marker="s", edgecolor="black", label="Anneau externe")
    ax.legend(loc="lower right", fontsize=7); ax.axis("off")

    ax = plt.subplot(2, 4, 7); ax.set_title("7) LCHU (landmarks→anneaux)")
    ax.imshow(norm_lchu)
    ax.set_aspect(norm_lchu.shape[0] / norm_lchu.shape[1]); ax.axis("off")

    ax = plt.subplot(2, 4, 8); ax.set_title("8) Daugman amélioré")
    ax.imshow(norm_rs)
    ax.set_aspect(norm_rs.shape[0] / norm_rs.shape[1]); ax.axis("off")

    plt.tight_layout()
    plt.show()


# ===================================================================
#                          ENTRY POINT
# ===================================================================
def main():
    """Lance l'inférence sur les 5 dernières images du split de validation."""
    cfg = UBIRIS_CONFIG
    print(f"🚀 Inférence UBIRIS — modèle: {cfg.model_path}")

    model = IrisMorphNetUbiris(in_ch=4, n_cls=3, n_lmk=512,
                                  img_shape=(cfg.img_h, cfg.img_w)).to(DEVICE)
    if not os.path.isfile(cfg.model_path):
        raise FileNotFoundError(f"Poids introuvables: {cfg.model_path}")
    model.load_state_dict(torch.load(cfg.model_path, map_location=DEVICE))
    model.eval()

    val_ds = UbirisDataset(
        image_dir=os.path.join(cfg.base_dir, "val", "Im"),
        iris_mask_dir=os.path.join(cfg.base_dir, "val", "iris_edge_mask"),
        pupil_mask_dir=os.path.join(cfg.base_dir, "val", "pupil_edge_mask"),
        iris_edge_dir=os.path.join(cfg.base_dir, "val", "iris_edge"),
        landmarks_dir=os.path.join(cfg.base_dir, "val", "landmarks"),
        img_h=cfg.img_h, img_w=cfg.img_w,
    )
    print(f"📂 {len(val_ds)} images dans le split val")

    n = len(val_ds)
    for idx in range(max(0, n - 5), n):
        process_single_image(model, val_ds[idx], idx)


if __name__ == "__main__":
    main()
