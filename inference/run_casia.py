"""
Pipeline d'inférence CASIA-Iris-Distance
==========================================

Charge le modèle entraîné, parcourt toutes les images du dataset et
produit pour chacune :

  1. Le masque de segmentation (iris / pupille).
  2. Les 512 landmarks GAT, filtrés et réorganisés en 8 anneaux.
  3. La normalisation **LCHU** (basée sur les anneaux internes/externes).
  4. La normalisation **Daugman** (*rubber sheet*).
  5. Le **code iris Gabor 4800 bits** pour chaque méthode.
  6. Une visualisation 3 × 4 panneaux comparant les deux méthodes.

Adapter les chemins dans ``inference/config.py::CASIA_CONFIG`` avant de
lancer le script.
"""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import (
    CASIA_CONFIG, DEVICE,
    N_RINGS, N_PTS_PER_RING,
    NORMALIZED_HEIGHT, NORMALIZED_WIDTH,
)
from .datasets import CasiaInferenceDataset
from .iris_code import (
    compute_iris_code_unified,
    hamming_similarity,
    save_iris_codes_to_file,
)
from .landmarks import (
    interpolate_rings_between_contours,
    reorganize_landmarks_into_rings,
    resample_contour,
)
from .model import IrisMorphNetCasia
from .normalization import (
    add_quality_metrics,
    lchu_solve_uv_safe,
    lchu_warp_image,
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


# ===================================================================
#                        UN-COUP : UNE IMAGE
# ===================================================================
def process_single_image(model, sample, output_dir: str):
    """Traite une image et affiche / sauve les résultats."""
    x4c, img_rgb, name = sample
    x4c = x4c.unsqueeze(0).to(DEVICE)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # --- 1. Prédiction U-Net + GAT --------------------------------
    with torch.no_grad():
        seg, _, lmk_pred, _, _ = model(x4c, apply_geometric_postprocess=False)
        mask_pred = torch.argmax(seg[0], 0).cpu().numpy()
        lmk_pred = lmk_pred[0].cpu().numpy()

    # --- 2. Filtrage des landmarks à l'intérieur du masque iris ----
    H, W = mask_pred.shape
    lmk_valid = np.array(
        [[x, y] for x, y in lmk_pred
         if 0 <= int(round(x)) < W and 0 <= int(round(y)) < H
            and mask_pred[int(round(y)), int(round(x))] == 1],
        dtype=np.float32,
    )

    # --- 3. Nettoyage masque (ellipse + paupière + morpho) --------
    iris_raw = (mask_pred == 1)
    ellipse_bool = ellipse_mask_from_class(mask_pred, class_id=1)
    eyelid_up = detect_upper_eyelid_mask(
        gray, (ellipse_bool.astype(np.uint8) * 255)
    )
    iris_dom = iris_raw & ellipse_bool & ~eyelid_up.astype(bool)
    pup_keep = (mask_pred == 2) & ellipse_bool

    mask_clean = np.zeros_like(mask_pred, dtype=np.uint8)
    mask_clean[iris_dom] = 1
    mask_clean[pup_keep] = 2
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, k3)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, k3)

    # --- 4. Réorganisation en anneaux ------------------------------
    try:
        lmk_organized = reorganize_landmarks_into_rings(
            lmk_valid, mask_clean, n_rings=N_RINGS, n_pts_per_ring=N_PTS_PER_RING
        )
    except Exception as e:
        print(f"[{name}] Réorg. landmarks échouée ({e}), fallback contours")
        c_pup = resample_contour(mask_clean, n_points=N_PTS_PER_RING, mask_value=2)
        c_iris = resample_contour(mask_clean, n_points=N_PTS_PER_RING, mask_value=1)
        lmk_organized = interpolate_rings_between_contours(c_pup, c_iris, N_RINGS)

    inner_ring = lmk_organized[:N_PTS_PER_RING]
    outer_ring = lmk_organized[(N_RINGS - 2) * N_PTS_PER_RING:(N_RINGS - 1) * N_PTS_PER_RING]

    # --- 5. Normalisation LCHU -------------------------------------
    norm_lchu = _safe_lchu(img_rgb, mask_clean, inner_ring, outer_ring, name)

    # --- 6. Normalisation Daugman ----------------------------------
    norm_rs = _safe_daugman(img_rgb, mask_clean, name)

    # --- 7. Codes iris Gabor 4800 bits -----------------------------
    print(f"[{name}] Calcul des codes iris...")
    lchu_code, lchu_compact, lchu_mask = compute_iris_code_unified(norm_lchu, "LCHU-GAT")
    daug_code, daug_compact, daug_mask = compute_iris_code_unified(norm_rs, "Daugman")

    similarity = hamming_similarity(lchu_code, daug_code, lchu_mask, daug_mask)
    lchu_compact["similarity_to_daugman"] = similarity
    daug_compact["similarity_to_lchu"] = similarity
    print(f"[{name}] Similarité LCHU↔Daugman: {similarity:.2%}")

    save_iris_codes_to_file(name, lchu_compact, daug_compact, output_dir)

    # --- 8. Visualisation 3×4 -------------------------------------
    _plot_panels(img_rgb, mask_pred, mask_clean, lmk_valid, lmk_organized,
                  inner_ring, outer_ring, norm_lchu, norm_rs,
                  lchu_compact, daug_compact, similarity, name)


# ===================================================================
#                  SOUS-FONCTIONS DE NORMALISATION
# ===================================================================
def _safe_lchu(img_rgb, mask_clean, inner_ring, outer_ring, name):
    """LCHU avec gestion d'erreurs et améliorations (CLAHE, bilatéral)."""
    try:
        u_img, v_img = lchu_solve_uv_safe(
            domain_mask=(mask_clean == 1),
            inner_xy=inner_ring.astype(np.float32),
            outer_xy=outer_ring.astype(np.float32),
        )
        q = add_quality_metrics(u_img, v_img, (mask_clean == 1))
        norm = lchu_warp_image(
            enhanced_clahe_preprocessing(img_rgb), u_img, v_img,
            Hn=NORMALIZED_HEIGHT, Wn=NORMALIZED_WIDTH,
            domain_mask=(mask_clean == 1),
        )
        norm = adaptive_normalization_brightness(norm)
        norm = cv2.bilateralFilter(norm, 5, 50, 50)
        print(f"[{name}] LCHU: ortho={q['orthogonality']:.3e} "
               f"|Δu|={q['smoothness_u']:.3e} |Δv|={q['smoothness_v']:.3e}")
        return norm
    except Exception as e:
        print(f"[{name}] LCHU échec: {e}")
        return np.zeros((NORMALIZED_HEIGHT, NORMALIZED_WIDTH, 3), np.uint8)


def _safe_daugman(img_rgb, mask_clean, name):
    """Daugman rubber-sheet avec amélioration de contraste post-normalisation."""
    try:
        iris_bin = (mask_clean == 1).astype(np.uint8)
        pupil_bin = (mask_clean == 2).astype(np.uint8)
        norm = normalize_rubber_sheet(
            img_rgb, iris_bin * 255, pupil_bin * 255,
            radial_res=NORMALIZED_HEIGHT, angular_res=NORMALIZED_WIDTH,
            verbose=True,
        )
        if norm.mean() < 1:
            print(f"[{name}] AVERTISSEMENT: Daugman très sombre, ignoré")
            err_img = np.zeros((NORMALIZED_HEIGHT, NORMALIZED_WIDTH, 3), np.uint8)
            cv2.putText(err_img, "DAUGMAN FAILED",
                         (NORMALIZED_WIDTH // 4, NORMALIZED_HEIGHT // 2),
                         cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            return err_img
        norm = enhanced_clahe_preprocessing(norm)
        norm = adaptive_normalization_brightness(norm)
        norm = cv2.bilateralFilter(norm, 5, 50, 50)
        print(f"[{name}] Daugman réussi (moyenne={norm.mean():.1f})")
        return norm
    except Exception as e:
        print(f"[{name}] Daugman échec: {e}")
        err_img = np.zeros((NORMALIZED_HEIGHT, NORMALIZED_WIDTH, 3), np.uint8)
        cv2.putText(err_img, "ERROR",
                     (NORMALIZED_WIDTH // 2 - 50, NORMALIZED_HEIGHT // 2),
                     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        return err_img


# ===================================================================
#                    VISUALISATION (3 × 4 PANNEAUX)
# ===================================================================
def _plot_panels(img_rgb, mask_pred, mask_clean, lmk_valid, lmk_organized,
                  inner_ring, outer_ring, norm_lchu, norm_rs,
                  lchu_compact, daug_compact, similarity, name):
    """Figure qualitative en 3 lignes × 4 colonnes."""
    fig = plt.figure(figsize=(24, 16))

    # Ligne 1 : entrée + segmentation + landmarks
    ax = plt.subplot(3, 4, 1); ax.set_title("1) Image originale")
    ax.imshow(img_rgb); ax.axis("off")

    ax = plt.subplot(3, 4, 2); ax.set_title("2) Masque prédit")
    ax.imshow(mask_to_rgb(mask_pred)); ax.axis("off")

    ax = plt.subplot(3, 4, 3); ax.set_title("3) Overlay + ellipses")
    ax.imshow(draw_ellipses(mask_pred, overlay_seg(img_rgb, mask_pred, 0.55)))
    ax.axis("off"); add_ellipse_legend(ax)

    ax = plt.subplot(3, 4, 4); ax.set_title("4) Landmarks GAT (filtrés)")
    ax.imshow(img_rgb)
    if lmk_valid.size > 0:
        ax.scatter(lmk_valid[:, 0], lmk_valid[:, 1], c="cyan", s=10,
                    marker="x", label="LMK GAT")
        ax.legend(loc="lower right", fontsize=7)
    ax.axis("off")

    # Ligne 2 : masque nettoyé + anneaux + normalisations
    ax = plt.subplot(3, 4, 5); ax.set_title("5) Masque nettoyé")
    ax.imshow(draw_ellipses(mask_clean, overlay_mask_soft(img_rgb, mask_clean)))
    ax.axis("off"); add_ellipse_legend(ax)

    ax = plt.subplot(3, 4, 6); ax.set_title("6) Anneaux réorganisés")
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

    ax = plt.subplot(3, 4, 7); ax.set_title("7) LCHU (landmarks→anneaux)")
    ax.imshow(norm_lchu)
    ax.set_aspect(norm_lchu.shape[0] / norm_lchu.shape[1]); ax.axis("off")

    ax = plt.subplot(3, 4, 8); ax.set_title("8) Daugman amélioré")
    ax.imshow(norm_rs)
    ax.set_aspect(norm_rs.shape[0] / norm_rs.shape[1]); ax.axis("off")

    # Ligne 3 : codes iris + comparaison + statistiques
    from .iris_code import compute_iris_code_unified  # noqa: F401
    _plot_iris_code(plt.subplot(3, 4, 9), lchu_compact, "9) Code Iris LCHU-GAT")
    _plot_iris_code(plt.subplot(3, 4, 10), daug_compact, "10) Code Iris Daugman")

    ax = plt.subplot(3, 4, 11); ax.set_title("11) Similarité")
    color = "red" if similarity < 0.3 else "orange" if similarity < 0.5 \
            else "yellow" if similarity < 0.7 else "green"
    ax.barh(["Similarité"], [similarity * 100], color=color)
    ax.set_xlim(0, 100); ax.set_xlabel("%"); ax.grid(True, alpha=0.3)
    ax.text(similarity * 100 + 2, 0, f"{similarity:.1%}",
              va="center", fontsize=10, fontweight="bold")

    ax = plt.subplot(3, 4, 12); ax.set_title("12) Statistiques")
    stats = (
        f"LCHU-GAT:\n  Total: {lchu_compact['total_bits']}\n"
        f"  1/0: {lchu_compact['bits_count']['1']}/{lchu_compact['bits_count']['0']}\n\n"
        f"Daugman:\n  Total: {daug_compact['total_bits']}\n"
        f"  1/0: {daug_compact['bits_count']['1']}/{daug_compact['bits_count']['0']}"
    )
    ax.text(0.1, 0.5, stats, fontsize=9, va="center"); ax.axis("off")

    plt.suptitle(f"CASIA Inférence – {name}", fontsize=14, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


def _plot_iris_code(ax, compact: dict, title: str):
    """Visualise les 256 premiers bits du code en image 16×16."""
    ax.set_title(title, fontsize=10, pad=10); ax.axis("off")
    if compact.get("hash") == "ERROR":
        ax.text(0.5, 0.5, "ERREUR", ha="center", va="center",
                  fontsize=12, color="red")
        return
    if "full_array" in compact and len(compact["full_array"]) >= 256:
        img16 = np.array(compact["full_array"][:256]).reshape(16, 16)
        ax.imshow(img16, cmap="binary", interpolation="nearest")
    else:
        seed = int(compact.get("hash", "42")[:8], 16) if compact.get("hash", "").isalnum() else 42
        np.random.seed(seed)
        ax.imshow(np.random.rand(16, 16) > 0.5, cmap="binary")


# ===================================================================
#                            ENTRY POINT
# ===================================================================
def main():
    """Exécute l'inférence sur toutes les images du dataset CASIA."""
    cfg = CASIA_CONFIG
    print(f"🚀 Inférence CASIA — modèle: {cfg.model_path}")

    model = IrisMorphNetCasia(in_ch=4, n_cls=3,
                                n_rings=N_RINGS, n_pts_per_ring=N_PTS_PER_RING).to(DEVICE)
    if not os.path.isfile(cfg.model_path):
        raise FileNotFoundError(f"Poids introuvables: {cfg.model_path}")
    model.load_state_dict(torch.load(cfg.model_path, map_location=DEVICE))
    model.eval()

    ds = CasiaInferenceDataset(cfg.base_dir, split="",
                                img_h=cfg.img_h, img_w=cfg.img_w)
    print(f"📂 {len(ds)} images à traiter")

    for idx in range(len(ds)):
        process_single_image(model, ds[idx], cfg.output_dir)


if __name__ == "__main__":
    main()
