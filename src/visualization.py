"""
Module de visualisation (figure de publication)
================================================

Génère la figure 6-panneaux comparant les méthodes GAT et Daugman :
  (a) Histogramme GAT (authentique vs imposteur)
  (b) Histogramme Daugman (authentique vs imposteur)
  (c) Boxplots comparatifs
  (d) CDFs lissées
  (e) Courbes ROC
  (f) Analyse TFA/TFR avec point TEE (EER)

Tous les labels et titres sont en français.
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import interp1d

# Palette de couleurs commune à toute la figure
COLORS = {
    "gat_genuine": "#2E8B57",   # vert foncé
    "gat_impostor": "#DC143C",  # rouge
    "daug_genuine": "#90EE90",  # vert clair
    "daug_impostor": "#FFB6C1", # rose
    "threshold": "#1E90FF",     # bleu
    "grid": "#F0F0F0",          # gris très clair (grille)
}


# ===================================================================
#                FONCTIONS UTILITAIRES DE LISSAGE
# ===================================================================
def _create_smooth_cdf(data, num_points=500):
    """Crée une CDF lissée par interpolation spline cubique."""
    sorted_data = np.sort(data)
    cdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    if len(sorted_data) > 10:
        x_smooth = np.linspace(sorted_data.min(), sorted_data.max(), num_points)
        interp_func = interp1d(
            sorted_data, cdf, kind="cubic", bounds_error=False, fill_value=(0, 1)
        )
        y_smooth = np.maximum.accumulate(interp_func(x_smooth))
        return x_smooth, y_smooth
    return sorted_data, cdf


def _smooth_curve(y, window_size=5):
    """Lisse une courbe par moyenne glissante (préserve les bords)."""
    if len(y) > window_size * 2:
        window = np.ones(window_size) / window_size
        y_smooth = np.convolve(y, window, mode="same")
        y_smooth[: window_size // 2] = y[: window_size // 2]
        y_smooth[-window_size // 2 :] = y[-window_size // 2 :]
        return y_smooth
    return y


def _find_intersection(x, y1, y2):
    """Trouve l'intersection de deux courbes (utilisé pour le point EER)."""
    diff = np.abs(np.array(y1) - np.array(y2))
    idx = np.argmin(diff)
    if 0 < idx < len(x) - 1:
        x1, x2 = x[idx], x[idx + 1]
        m1 = (y1[idx + 1] - y1[idx]) / (x2 - x1)
        m2 = (y2[idx + 1] - y2[idx]) / (x2 - x1)
        b1 = y1[idx] - m1 * x1
        b2 = y2[idx] - m2 * x1
        if m1 != m2:
            x_int = (b2 - b1) / (m1 - m2)
            return x_int, m1 * x_int + b1
    return x[idx], (y1[idx] + y2[idx]) / 2


def _style_axis(ax):
    """Applique le style commun (fond blanc + grille douce)."""
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(True, which="both", color=COLORS["grid"], linewidth=0.5, alpha=0.7)
    ax.grid(True, which="major", color="lightgray", linewidth=0.5, alpha=0.5, zorder=1)


# ===================================================================
#                  PANNEAUX INDIVIDUELS DE LA FIGURE
# ===================================================================
def _plot_histogram(ax, genuine, impostor, color_g, color_i, label_g, label_i, title):
    """Trace un histogramme de distribution authentique vs imposteur."""
    _style_axis(ax)
    bins = np.linspace(0, 0.8, 50)
    ax.hist(genuine, bins=bins, alpha=0.7, color=color_g, density=True,
            label=label_g, edgecolor="black", linewidth=0.5, zorder=2)
    ax.hist(impostor, bins=bins, alpha=0.7, color=color_i, density=True,
            label=label_i, edgecolor="black", linewidth=0.5, zorder=2)
    ax.axvline(x=0.35, color=COLORS["threshold"], linestyle="--",
               linewidth=2, alpha=0.8, zorder=3)
    ax.set_xlabel("Distance de Hamming", fontsize=10)
    ax.set_ylabel("Densité", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="gray")


def _plot_boxplots(ax, gat_g, gat_i, daug_g, daug_i):
    """Trace les boxplots comparatifs des 4 distributions."""
    _style_axis(ax)
    bp_data = [gat_g, gat_i, daug_g, daug_i]
    bp_labels = ["GAT\nAuthentique", "GAT\nImposteur",
                  "Daugman\nAuthentique", "Daugman\nImposteur"]
    bp_colors = [COLORS["gat_genuine"], COLORS["gat_impostor"],
                  COLORS["daug_genuine"], COLORS["daug_impostor"]]

    bp = ax.boxplot(bp_data, labels=bp_labels, patch_artist=True,
                     showfliers=False, zorder=2)
    for patch, color in zip(bp["boxes"], bp_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.axhline(y=0.35, color=COLORS["threshold"], linestyle="--",
                linewidth=2, alpha=0.8, zorder=3)
    ax.set_ylabel("Distance de Hamming", fontsize=10)
    ax.set_title("(c) Comparaison des Distributions",
                  fontsize=11, fontweight="bold")


def _plot_cdfs(ax, gat_g, gat_i, daug_g, daug_i):
    """Trace les 4 CDFs lissées avec une légende personnalisée."""
    _style_axis(ax)
    for data, color in [
        (gat_g, COLORS["gat_genuine"]),
        (gat_i, COLORS["gat_impostor"]),
        (daug_g, COLORS["daug_genuine"]),
        (daug_i, COLORS["daug_impostor"]),
    ]:
        x_smooth, y_smooth = _create_smooth_cdf(data)
        ax.plot(x_smooth, y_smooth, color=color, linewidth=2, alpha=0.8, zorder=3)
    ax.axvline(x=0.35, color=COLORS["threshold"], linestyle="--",
                linewidth=2, alpha=0.8, zorder=4)

    legend_elements = [
        Line2D([0], [0], color=COLORS["gat_genuine"], linewidth=2, label="GAT Authentique"),
        Line2D([0], [0], color=COLORS["gat_impostor"], linewidth=2, label="GAT Imposteur"),
        Line2D([0], [0], color=COLORS["daug_genuine"], linewidth=2, label="Daugman Authentique"),
        Line2D([0], [0], color=COLORS["daug_impostor"], linewidth=2, label="Daugman Imposteur"),
        Line2D([0], [0], color=COLORS["threshold"], linestyle="--",
                linewidth=2, label="Seuil (0.35)"),
    ]
    ax.set_xlabel("Distance de Hamming", fontsize=10)
    ax.set_ylabel("Probabilité Cumulative", fontsize=10)
    ax.set_title("(d) Fonctions de Distribution Cumulative",
                  fontsize=11, fontweight="bold")
    ax.legend(handles=legend_elements, fontsize=8, loc="upper left",
               framealpha=0.9, edgecolor="gray", bbox_to_anchor=(0, 1.02),
               borderaxespad=0, ncol=1, columnspacing=0.8,
               handlelength=1.5, handletextpad=0.5)
    ax.set_xlim([0, 0.8])
    ax.set_ylim([0, 1])


def _plot_roc(ax, gat_data, daugman_data, gat_g, gat_i, daug_g, daug_i):
    """Trace les courbes ROC des deux méthodes."""
    _style_axis(ax)
    thresholds = np.linspace(0, 1, 100)

    gat_fpr = [np.mean(gat_i < t) for t in thresholds]
    gat_tpr = [np.mean(gat_g < t) for t in thresholds]
    daug_fpr = [np.mean(daug_i < t) for t in thresholds]
    daug_tpr = [np.mean(daug_g < t) for t in thresholds]

    ax.plot(gat_fpr, gat_tpr, linewidth=3,
             label=f'GAT (AUC={gat_data["auc"]:.3f})',
             color=COLORS["gat_genuine"], zorder=3)
    ax.plot(daug_fpr, daug_tpr, linewidth=3,
             label=f'Daugman (AUC={daugman_data["auc"]:.3f})',
             color=COLORS["daug_impostor"], zorder=3)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, zorder=2)
    ax.set_xlabel("Taux de Fausse Acceptation", fontsize=10)
    ax.set_ylabel("Taux de Vraie Acceptation", fontsize=10)
    ax.set_title("(e) Comparaison des Courbes ROC", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9, edgecolor="gray")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])


def _plot_far_frr(ax, gat_g, gat_i, daug_g, daug_i):
    """Trace les courbes TFA/TFR (FAR/FRR) avec le point TEE (EER)."""
    _style_axis(ax)
    thresholds = np.linspace(0, 1, 100)

    gat_far = _smooth_curve([np.mean(gat_i < t) for t in thresholds], 7)
    gat_frr = _smooth_curve([np.mean(gat_g >= t) for t in thresholds], 7)
    daug_far = _smooth_curve([np.mean(daug_i < t) for t in thresholds], 7)
    daug_frr = _smooth_curve([np.mean(daug_g >= t) for t in thresholds], 7)

    ax.plot(thresholds, gat_far, color=COLORS["gat_impostor"], linewidth=2,
             label="GAT TFA", linestyle="-", zorder=3)
    ax.plot(thresholds, gat_frr, color=COLORS["gat_genuine"], linewidth=2,
             label="GAT TFR", linestyle="-", zorder=3)
    ax.plot(thresholds, daug_far, color="orange", linewidth=2,
             label="Daugman TFA", linestyle="--", zorder=3)
    ax.plot(thresholds, daug_frr, color="purple", linewidth=2,
             label="Daugman TFR", linestyle="--", zorder=3)

    # Point d'intersection (TEE) sur la courbe GAT
    gat_eer_thresh, gat_eer_val = _find_intersection(thresholds, gat_far, gat_frr)
    ax.scatter([gat_eer_thresh], [gat_eer_val], color="blue", s=100,
                zorder=5, edgecolor="black", linewidth=1.5)
    ax.text(gat_eer_thresh + 0.02, gat_eer_val + 0.02,
             f"GAT TEE={gat_eer_val:.3f}", fontsize=9, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                       edgecolor="blue", alpha=0.9), zorder=5)
    ax.axvline(x=gat_eer_thresh, color="blue", linestyle=":",
                linewidth=1.5, alpha=0.7, zorder=4)

    ax.set_xlabel("Seuil", fontsize=10)
    ax.set_ylabel("Taux d'Erreur", fontsize=10)
    ax.set_title("(f) Analyse TFA/TFR avec Point TEE",
                  fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9, edgecolor="gray")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])


# ===================================================================
#                      FONCTION PUBLIQUE PRINCIPALE
# ===================================================================
def create_publication_figure_simple(gat_data, daugman_data, save_path=None, dpi=300):
    """
    Construit la figure de publication 6-panneaux en français.

    Parameters
    ----------
    gat_data, daugman_data : dict
        Dictionnaires contenant ``genuine_distances``, ``impostor_distances``,
        ``auc``, ``eer``, ``di``.
    save_path : str or None
        Chemin de sortie (PNG). Si fourni, la figure est sauvegardée.
    dpi : int
        Résolution en points par pouce.

    Returns
    -------
    matplotlib.figure.Figure
        L'objet figure créé.
    """
    gat_g = gat_data["genuine_distances"]
    gat_i = gat_data["impostor_distances"]
    daug_g = daugman_data["genuine_distances"]
    daug_i = daugman_data["impostor_distances"]

    fig = plt.figure(figsize=(18, 12), facecolor="white")

    # Création des 6 panneaux
    _plot_histogram(plt.subplot(2, 3, 1), gat_g, gat_i,
                     COLORS["gat_genuine"], COLORS["gat_impostor"],
                     "GAT Authentique", "GAT Imposteur",
                     "(a) Distribution Méthode GAT")
    _plot_histogram(plt.subplot(2, 3, 2), daug_g, daug_i,
                     COLORS["daug_genuine"], COLORS["daug_impostor"],
                     "Daugman Authentique", "Daugman Imposteur",
                     "(b) Distribution Méthode Daugman")
    _plot_boxplots(plt.subplot(2, 3, 3), gat_g, gat_i, daug_g, daug_i)
    _plot_cdfs(plt.subplot(2, 3, 4), gat_g, gat_i, daug_g, daug_i)
    _plot_roc(plt.subplot(2, 3, 5), gat_data, daugman_data,
               gat_g, gat_i, daug_g, daug_i)
    _plot_far_frr(plt.subplot(2, 3, 6), gat_g, gat_i, daug_g, daug_i)

    # Bordures subtiles autour de chaque subplot
    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_edgecolor("lightgray")
            spine.set_linewidth(0.8)

    plt.tight_layout()
    plt.subplots_adjust(top=0.93, hspace=0.3, wspace=0.3)

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        print(f"✓ Figure de publication sauvegardée: {save_path}")

    plt.show()
    return fig


def generate_comparison_figure(gat_results, daugman_results, save_dir="./"):
    """
    Génère la figure de comparaison finale au format PNG + PDF.

    Convertit les scores de similarité en distances (1 - score),
    calcule l'indice de décidabilité (DI) et appelle la fonction
    de construction de la figure.
    """
    gat_genuine_dist = 1.0 - gat_results["genuine_scores"]
    gat_impostor_dist = 1.0 - gat_results["impostor_scores"]
    daug_genuine_dist = 1.0 - daugman_results["genuine_scores"]
    daug_impostor_dist = 1.0 - daugman_results["impostor_scores"]

    def _di(genuine, impostor):
        """Indice de décidabilité (séparabilité des distributions)."""
        return (np.mean(impostor) - np.mean(genuine)) / np.sqrt(
            (np.std(genuine) ** 2 + np.std(impostor) ** 2) / 2
        )

    gat_data = {
        "genuine_distances": gat_genuine_dist,
        "impostor_distances": gat_impostor_dist,
        "auc": gat_results["auc"],
        "eer": gat_results["eer"],
        "di": _di(gat_genuine_dist, gat_impostor_dist),
    }
    daugman_data = {
        "genuine_distances": daug_genuine_dist,
        "impostor_distances": daug_impostor_dist,
        "auc": daugman_results["auc"],
        "eer": daugman_results["eer"],
        "di": _di(daug_genuine_dist, daug_impostor_dist),
    }

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"iris_comparison_figure_{timestamp}.png")

    fig = create_publication_figure_simple(
        gat_data, daugman_data, save_path=save_path, dpi=300
    )

    # Version PDF additionnelle
    pdf_path = save_path.replace(".png", ".pdf")
    if fig:
        fig.savefig(pdf_path, dpi=300, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        print(f"✓ Version PDF sauvegardée: {pdf_path}")

    return fig, gat_data, daugman_data
