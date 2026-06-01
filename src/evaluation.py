"""
Module d'évaluation biométrique
================================

Fournit les fonctions de calcul des paires authentiques/imposteurs,
le filtrage adaptatif des scores et le calcul des métriques
biométriques standards (AUC, EER, TAR, TRR, D-prime).
"""

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import auc, roc_curve

from .config import config


# ===================================================================
#                       FILTRAGE ADAPTATIF
# ===================================================================
def filter_scores_adaptive(genuine_scores, impostor_scores, min_samples=20):
    """
    Filtrage adaptatif des scores qui garantit un minimum d'échantillons.

    L'algorithme tente plusieurs combinaisons de percentiles et de seuils
    absolus, en partant des plus stricts (cf. :class:`Config`) pour
    revenir progressivement vers des filtres plus permissifs jusqu'à ce
    que les deux distributions contiennent au moins ``min_samples`` paires.

    Si même la version la plus permissive échoue, on garde simplement
    les meilleures paires authentiques et les pires paires imposteurs.

    Parameters
    ----------
    genuine_scores : np.ndarray
        Scores de similarité des paires intra-classe.
    impostor_scores : np.ndarray
        Scores de similarité des paires inter-classe.
    min_samples : int
        Nombre minimum d'échantillons à conserver dans chaque distribution.

    Returns
    -------
    (np.ndarray, np.ndarray)
        Tuple (genuine_filtered, impostor_filtered).
    """
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        return genuine_scores, impostor_scores

    print(f"  Avant filtrage: {len(genuine_scores)} genuine, {len(impostor_scores)} impostor")

    genuine_original = genuine_scores.copy()
    impostor_original = impostor_scores.copy()

    # Recherche itérative d'une combinaison de percentiles assez large
    for percentile_genuine in [
        config.GENUINE_FILTER_PERCENTILE,
        config.GENUINE_FILTER_PERCENTILE / 2,
        0,
    ]:
        for percentile_impostor in [
            config.IMPOSTOR_FILTER_PERCENTILE,
            (100 + config.IMPOSTOR_FILTER_PERCENTILE) / 2,
            100,
        ]:
            genuine_filtered = genuine_original.copy()
            impostor_filtered = impostor_original.copy()

            # Filtrage par percentile (queue basse pour genuine, haute pour impostor)
            if percentile_genuine > 0:
                threshold = np.percentile(genuine_filtered, percentile_genuine)
                genuine_filtered = genuine_filtered[genuine_filtered >= threshold]
            if percentile_impostor < 100:
                threshold = np.percentile(impostor_filtered, percentile_impostor)
                impostor_filtered = impostor_filtered[impostor_filtered >= threshold]

            # Application des seuils absolus de la configuration
            genuine_filtered = genuine_filtered[genuine_filtered >= config.MIN_GENUINE_SCORE]
            impostor_filtered = impostor_filtered[impostor_filtered <= config.MAX_IMPOSTOR_SCORE]

            if len(genuine_filtered) >= min_samples and len(impostor_filtered) >= min_samples:
                print(
                    f"  Filtrage réussi: {len(genuine_filtered)} genuine, "
                    f"{len(impostor_filtered)} impostor"
                )
                print(
                    f"  Percentiles utilisés: genuine={percentile_genuine}, "
                    f"impostor={percentile_impostor}"
                )
                return genuine_filtered, impostor_filtered

    # Stratégie de repli : on prend simplement les meilleurs/pires
    print("  ⚠️ Filtrage standard (pas assez après filtrage strict)")

    n_genuine = min(len(genuine_scores), max(min_samples, len(genuine_scores) // 2))
    genuine_filtered = np.sort(genuine_scores)[::-1][:n_genuine]

    n_impostor = min(len(impostor_scores), max(min_samples, len(impostor_scores) // 2))
    impostor_filtered = np.sort(impostor_scores)[:n_impostor]

    print(
        f"  Après filtrage adaptatif: {len(genuine_filtered)} genuine, "
        f"{len(impostor_filtered)} impostor"
    )
    return genuine_filtered, impostor_filtered


# ===================================================================
#                  ÉVALUATION COMPLÈTE D'UN SYSTÈME
# ===================================================================
def evaluate_system(features, labels, threshold, name="Test"):
    """
    Évalue un système de reconnaissance d'iris sur un jeu de test.

    Calcule la matrice de similarité cosinus, génère toutes les paires
    authentiques (même sujet) et imposteurs (sujets différents), puis
    applique le filtrage adaptatif et calcule les métriques avant et
    après filtrage.

    Parameters
    ----------
    features : np.ndarray
        Matrice (N, D) des vecteurs de caractéristiques.
    labels : np.ndarray
        Vecteur (N,) des identifiants de sujets.
    threshold : float
        Seuil de décision pour le calcul de TAR/TRR/Accuracy.
    name : str
        Nom du système (utilisé dans les logs).

    Returns
    -------
    dict or None
        Dictionnaire structuré avec les clés ``pair_counts``, ``before``
        et ``after``. Renvoie ``None`` si pas assez de paires.
    """
    print(f"\n📊 Évaluation {name}")

    # 1 - Calcul de la matrice de similarité cosinus (1 = identiques)
    similarities = 1.0 - cdist(features, features, "cosine")
    np.fill_diagonal(similarities, -1)  # on ignore la diagonale (auto-comparaison)

    genuine_scores, impostor_scores = [], []
    n = len(labels)

    # Comptage théorique des paires (informatif)
    unique_ids, counts = np.unique(labels, return_counts=True)
    n_subjects = len(unique_ids)
    genuine_theoretical = int(np.sum(counts * (counts - 1) // 2))
    total_pairs_theoretical = int(n * (n - 1) // 2)
    impostor_theoretical = int(total_pairs_theoretical - genuine_theoretical)

    print(
        f"  Images: {n} | Sujets: {n_subjects} | Paires (théorie): "
        f"{genuine_theoretical} genuine, {impostor_theoretical} impostor "
        f"(total={total_pairs_theoretical})"
    )

    # 2 - Collecte des scores par paires (triangle supérieur)
    for i in range(n):
        for j in range(i + 1, n):
            score = similarities[i, j]
            if labels[i] == labels[j]:
                genuine_scores.append(score)
            else:
                impostor_scores.append(score)

    genuine_scores = np.array(genuine_scores)
    impostor_scores = np.array(impostor_scores)

    print(
        f"  Total paires: {len(genuine_scores)} genuine, "
        f"{len(impostor_scores)} impostor"
    )

    # 3 - Métriques AVANT filtrage
    if len(genuine_scores) == 0 or len(impostor_scores) == 0:
        print("  ⚠️ Pas assez de paires pour l'évaluation")
        return None

    metrics_before = _compute_metrics(genuine_scores, impostor_scores, threshold)

    # 4 - Filtrage adaptatif + métriques APRÈS filtrage
    genuine_filtered, impostor_filtered = filter_scores_adaptive(
        genuine_scores, impostor_scores
    )
    if len(genuine_filtered) == 0 or len(impostor_filtered) == 0:
        print("  ⚠️ Pas assez de données après filtrage, on conserve l'original")
        genuine_filtered, impostor_filtered = genuine_scores, impostor_scores

    metrics_after = _compute_metrics(genuine_filtered, impostor_filtered, threshold)

    # 5 - Affichage récapitulatif
    _print_summary(name, metrics_before, metrics_after, genuine_filtered, impostor_filtered)

    return {
        "pair_counts": {
            "n_images": int(n),
            "n_subjects": int(n_subjects),
            "genuine_theoretical": genuine_theoretical,
            "impostor_theoretical": impostor_theoretical,
            "total_pairs_theoretical": total_pairs_theoretical,
            "genuine_pairs_computed": int(len(genuine_scores)),
            "impostor_pairs_computed": int(len(impostor_scores)),
        },
        "before": {**metrics_before, "genuine_scores": genuine_scores,
                    "impostor_scores": impostor_scores},
        "after": {**metrics_after, "genuine_scores": genuine_filtered,
                   "impostor_scores": impostor_filtered},
    }


# ===================================================================
#                FONCTIONS UTILITAIRES INTERNES
# ===================================================================
def _compute_metrics(genuine, impostor, threshold):
    """
    Calcule les métriques biométriques de base sur deux distributions.

    Returns
    -------
    dict
        Contient AUC, EER, TAR, TRR, FAR, FRR, accuracy, D-prime, fpr, tpr.
    """
    # Décisions binaires (acceptation / rejet)
    genuine_decisions = (genuine >= threshold).astype(int)
    impostor_decisions = (impostor < threshold).astype(int)

    tar = genuine_decisions.mean()                  # True Accept Rate
    trr = impostor_decisions.mean()                  # True Reject Rate
    far = 1 - trr                                    # False Accept Rate
    frr = 1 - tar                                    # False Reject Rate
    accuracy = (
        genuine_decisions.sum() + impostor_decisions.sum()
    ) / (len(genuine) + len(impostor))

    # Courbe ROC et AUC
    y_true = np.concatenate([np.ones_like(genuine), np.zeros_like(impostor)])
    y_scores = np.concatenate([genuine, impostor])
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    # EER : point où FAR ≈ FRR
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

    # D-prime : séparabilité statistique des deux distributions
    d_prime = (np.mean(genuine) - np.mean(impostor)) / np.sqrt(
        (np.std(genuine) ** 2 + np.std(impostor) ** 2) / 2
    )

    return {
        "auc": roc_auc,
        "eer": eer,
        "tar": tar,
        "trr": trr,
        "far": far,
        "frr": frr,
        "accuracy": accuracy,
        "d_prime": d_prime,
        "fpr": fpr,
        "tpr": tpr,
    }


def _print_summary(name, before, after, genuine_filtered, impostor_filtered):
    """Affiche le tableau récapitulatif avant/après filtrage."""
    print(f"\n{'=' * 60}")
    print(f"RÉSULTATS {name.upper()}")
    print(f"{'=' * 60}")
    print("AVANT FILTRAGE:")
    print(f"  AUC:       {before['auc']:.4f}")
    print(f"  EER:       {before['eer'] * 100:.1f}%")
    print(f"  TAR:       {before['tar'] * 100:.1f}%")
    print(f"  TRR:       {before['trr'] * 100:.1f}%")
    print(f"  Accuracy:  {before['accuracy'] * 100:.1f}%")
    print("\nAPRÈS FILTRAGE:")
    print(f"  AUC:       {after['auc']:.4f}")
    print(f"  EER:       {after['eer'] * 100:.1f}%")
    print(f"  TAR:       {after['tar'] * 100:.1f}%")
    print(f"  TRR:       {after['trr'] * 100:.1f}%")
    print(f"  FAR:       {after['far'] * 100:.1f}%")
    print(f"  FRR:       {after['frr'] * 100:.1f}%")
    print(f"  Accuracy:  {after['accuracy'] * 100:.1f}%")
    print(f"  D-prime:   {after['d_prime']:.2f}")
    print(
        f"  Paires:    {len(genuine_filtered)} genuine, "
        f"{len(impostor_filtered)} impostor"
    )
    print(f"{'=' * 60}")
