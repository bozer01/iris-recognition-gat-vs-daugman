"""
Pipeline principal — Comparaison GAT vs Daugman
================================================

Orchestre toute la chaîne :
  1. Chargement des datasets (LCHU / Daugman) depuis CSV de split.
  2. Extraction des caractéristiques (LBP + statistiques).
  3. Normalisation z-score + réduction de dimension (ACP).
  4. Évaluation biométrique (AUC, EER, TAR, etc.).
  5. Génération de la figure de publication 6-panneaux.
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .config import config
from .evaluation import evaluate_system
from .features import extract_features_final
from .preprocessing import load_and_preprocess_final
from .visualization import generate_comparison_figure


# ===================================================================
#                  CHARGEMENT DES DATASETS
# ===================================================================
def load_split_from_csv(csv_path, root_dir, norm_subdir):
    """
    Charge les splits train/val/test depuis un fichier CSV de partitionnement.

    Le CSV doit contenir au moins les colonnes ``image_path``,
    ``subject_id`` et ``split`` (valeurs ``train``/``val``/``test``).

    Parameters
    ----------
    csv_path : str
        Chemin vers le CSV ``dataset_split_subjects.csv``.
    root_dir : str
        Racine du dataset (contient les sous-dossiers ``train/``, ``val/``, ``test/``).
    norm_subdir : str
        Sous-dossier contenant les iris normalisés (ex. ``A_norm``).

    Returns
    -------
    tuple
        ``((train_paths, train_labels), (val_paths, val_labels), (test_paths, test_labels))``
    """
    df = pd.read_csv(csv_path)
    data = {}
    for split_name in ["train", "val", "test"]:
        subset = df[df["split"] == split_name]
        image_paths, labels = [], []
        for _, row in subset.iterrows():
            fname = os.path.basename(str(row["image_path"]))
            img_path = os.path.join(root_dir, split_name, norm_subdir, fname)
            if os.path.exists(img_path):
                image_paths.append(img_path)
                labels.append(str(row["subject_id"]))
        data[split_name] = (image_paths, labels)
        print(f"✓ {split_name}: {len(image_paths)} images")
    return data["train"], data["val"], data["test"]


# ===================================================================
#                  EXTRACTION DES FEATURES EN LOT
# ===================================================================
def extract_all_features(image_paths, labels, name=""):
    """
    Applique l'extraction de features à une liste d'images.

    Parameters
    ----------
    image_paths : list[str]
        Chemins des images à traiter.
    labels : list[str]
        Étiquettes (ID sujet) associées.
    name : str
        Nom du split (pour la barre de progression).

    Returns
    -------
    (np.ndarray, np.ndarray)
        Matrice de features (N, D) et vecteur de labels (N,).
    """
    features_list, labels_list = [], []
    print(f"🔍 Extraction {name}...")
    for img_path, label in tqdm(zip(image_paths, labels),
                                  total=len(image_paths), desc=name):
        try:
            img = load_and_preprocess_final(img_path)
            if img is not None:
                features_list.append(extract_features_final(img))
                labels_list.append(label)
        except Exception:
            continue

    if not features_list:
        return np.array([]), np.array([])

    X = np.array(features_list)
    y = np.array(labels_list)
    print(f"✓ {name}: {X.shape[0]} échantillons, {X.shape[1]} features")
    return X, y


# ===================================================================
#                      PIPELINE PRINCIPAL
# ===================================================================
def main_fusionne():
    """Pipeline complet : traite les deux datasets et génère la figure finale."""
    print("🚀 SYSTÈME DE RECONNAISSANCE D'IRIS - VERSION FUSIONNÉE")
    print("Comparaison GAT vs Daugman avec génération de figure de publication")

    # Définition des deux datasets à comparer
    DATASETS = {
        "LCHU": {
            "ROOT": r"C:\Users\Bozer\Desktop\ve\Dataset_A_LCHU",
            "NORM_SUBDIR": "A_norm",
            "NAME": "GAT",
        },
        "DAUGMAN": {
            "ROOT": r"C:\Users\Bozer\Desktop\ve\Dataset_B_Daugman",
            "NORM_SUBDIR": "B_norm",
            "NAME": "Daugman",
        },
    }

    results = {}

    # ---------- Boucle sur chaque dataset ----------
    for ds_name, ds in DATASETS.items():
        print("\n" + "=" * 80)
        print(f"🚀 TRAITEMENT DATASET : {ds_name}")
        print("=" * 80)

        # Préparation des dossiers de sortie
        RESULT_DIR = os.path.join(config.BASE_DIR, f"lbp_final_system_{ds_name}")
        PLOT_DIR = os.path.join(config.BASE_DIR, f"lbp_final_plots_{ds_name}")
        os.makedirs(RESULT_DIR, exist_ok=True)
        os.makedirs(PLOT_DIR, exist_ok=True)

        # Chargement des splits depuis CSV
        print("\n📂 Chargement des données...")
        split_csv = os.path.join(ds["ROOT"], "dataset_split_subjects.csv")
        try:
            (train_paths, train_labels), \
            (val_paths, val_labels), \
            (test_paths, test_labels) = load_split_from_csv(
                split_csv, ds["ROOT"], ds["NORM_SUBDIR"]
            )
        except Exception as e:
            print(f"❌ Erreur chargement {ds_name}: {e}")
            continue

        # Extraction des features sur les 3 splits
        print(f"\n{'=' * 60}")
        print("EXTRACTION DES FEATURES")
        print(f"{'=' * 60}")
        X_train, y_train = extract_all_features(train_paths, train_labels, "Train")
        X_val, y_val = extract_all_features(val_paths, val_labels, "Validation")
        X_test, y_test = extract_all_features(test_paths, test_labels, "Test")

        if X_test.shape[0] == 0:
            print(f"❌ Aucune donnée extraite pour {ds_name}")
            continue

        # Normalisation z-score (fit sur train, transform sur tous)
        print(f"\n{'=' * 60}")
        print("PRÉ-TRAITEMENT")
        print(f"{'=' * 60}")
        scaler = StandardScaler()
        if len(X_train) > 0:
            scaler.fit(X_train)
            X_test_scaled = scaler.transform(X_test)
        else:
            X_test_scaled = X_test

        # Réduction de dimension par ACP (optionnelle)
        if config.USE_PCA and X_test_scaled.shape[1] > config.PCA_COMPONENTS:
            pca = PCA(n_components=min(config.PCA_COMPONENTS, X_test_scaled.shape[1]))
            if len(X_train) > 0:
                pca.fit(scaler.transform(X_train))
                X_test_pca = pca.transform(X_test_scaled)
                variance = float(np.sum(pca.explained_variance_ratio_))
                print(f"📉 PCA: {X_test_scaled.shape[1]} → {X_test_pca.shape[1]} features")
                print(f"  Variance expliquée: {variance:.3f} ({variance * 100:.1f}%)")
            else:
                X_test_pca = X_test_scaled
        else:
            X_test_pca = X_test_scaled

        print(f"\n📊 Dimensions finales: Test = {X_test_pca.shape}")

        # Évaluation biométrique (seuil par défaut = 0.5)
        optimal_threshold = 0.5
        test_results = evaluate_system(X_test_pca, y_test, optimal_threshold, ds_name)

        # Stockage pour la figure finale
        if test_results:
            results[ds_name] = {
                "genuine_scores": test_results["after"]["genuine_scores"],
                "impostor_scores": test_results["after"]["impostor_scores"],
                "auc": test_results["after"]["auc"],
                "eer": test_results["after"]["eer"],
                "d_prime": test_results["after"]["d_prime"],
                "num_images": test_results["pair_counts"]["n_images"],
                "num_subjects": test_results["pair_counts"]["n_subjects"],
                "genuine_pairs": len(test_results["after"]["genuine_scores"]),
                "impostor_pairs": len(test_results["after"]["impostor_scores"]),
            }

    # ---------- Génération de la figure de comparaison ----------
    if "LCHU" in results and "DAUGMAN" in results:
        print("\n" + "=" * 80)
        print("🎨 GÉNÉRATION DE LA FIGURE DE PUBLICATION")
        print("=" * 80)

        figures_dir = os.path.join(config.BASE_DIR, "publication_figures")
        os.makedirs(figures_dir, exist_ok=True)

        print("\nGénération de la figure de comparaison...")
        fig, gat_data, daugman_data = generate_comparison_figure(
            results["LCHU"], results["DAUGMAN"], save_dir=figures_dir
        )

        _print_results_summary(results, gat_data, daugman_data, figures_dir)

    else:
        print("\n⚠️ Impossible de générer la figure: datasets manquants.")
        for k in results:
            print(f"✓ Dataset {k} traité")

    print("\n" + "=" * 80)
    print("✅ ANALYSE TERMINÉE!")
    print("=" * 80)


def _print_results_summary(results, gat_data, daugman_data, figures_dir):
    """Affiche et sauvegarde le tableau récapitulatif des performances."""
    rows = [
        ("AUC", f"{results['LCHU']['auc']:.4f}",
                f"{results['DAUGMAN']['auc']:.4f}",
                f"{results['LCHU']['auc'] - results['DAUGMAN']['auc']:+.4f}"),
        ("EER (%)", f"{results['LCHU']['eer'] * 100:.2f}",
                    f"{results['DAUGMAN']['eer'] * 100:.2f}",
                    f"{(results['LCHU']['eer'] - results['DAUGMAN']['eer']) * 100:+.2f}"),
        ("D-prime", f"{results['LCHU']['d_prime']:.2f}",
                    f"{results['DAUGMAN']['d_prime']:.2f}",
                    f"{results['LCHU']['d_prime'] - results['DAUGMAN']['d_prime']:+.2f}"),
        ("DI", f"{gat_data['di']:.3f}",
                f"{daugman_data['di']:.3f}",
                f"{gat_data['di'] - daugman_data['di']:+.3f}"),
        ("Images", str(results["LCHU"]["num_images"]),
                    str(results["DAUGMAN"]["num_images"]), ""),
        ("Paires Genuine", str(results["LCHU"]["genuine_pairs"]),
                            str(results["DAUGMAN"]["genuine_pairs"]), ""),
        ("Paires Impostor", str(results["LCHU"]["impostor_pairs"]),
                             str(results["DAUGMAN"]["impostor_pairs"]), ""),
    ]

    print("\n" + "=" * 80)
    print("📊 RÉSUMÉ DES PERFORMANCES")
    print("=" * 80)
    print(f"{'Métrique':<20} {'GAT':<15} {'Daugman':<15} {'Différence':<15}")
    print("-" * 65)
    for metric, gat, daug, diff in rows:
        print(f"{metric:<20} {gat:<15} {daug:<15} {diff:<15}")

    # Sauvegarde texte
    summary_path = os.path.join(figures_dir, "performance_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("RÉSUMÉ DES PERFORMANCES - GAT vs Daugman\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Date: {pd.Timestamp.now()}\n\n")
        f.write(f"{'Métrique':<20} {'GAT':<15} {'Daugman':<15} {'Différence':<15}\n")
        f.write("-" * 65 + "\n")
        for metric, gat, daug, diff in rows:
            f.write(f"{metric:<20} {gat:<15} {daug:<15} {diff:<15}\n")

    print(f"\n✅ Figure de publication générée dans: {figures_dir}")
    print(f"📄 Résumé des performances: {summary_path}")


if __name__ == "__main__":
    main_fusionne()
