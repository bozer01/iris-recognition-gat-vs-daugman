# Reconnaissance d'Iris : Comparaison GAT vs Daugman

> Pipeline complet de reconnaissance d'iris en Python comparant deux
> méthodes de normalisation :
> **GAT / LCHU** (*Graph Attention Network → Local Curvature Hyperbolic Unwrapping*)
> et **Daugman** (*rubber sheet* classique).
>
> Le dépôt couvre les trois étapes du flux de recherche : **entraînement
> du modèle GAT** (PyTorch + PyTorch Geometric), **inférence** sur
> CASIA-Iris-Distance et UBIRIS.v2, et **benchmark biométrique**
> (LBP + ACP + cosinus) qui produit une figure de publication
> entièrement en français.

![Architecture GAT](docs/arch_v4_GAT.png)

---

## Sommaire

- [Aperçu](#aperçu)
- [Pipeline en 3 étapes](#pipeline-en-3-étapes)
- [Structure du projet](#structure-du-projet)
- [Datasets utilisés](#datasets-utilisés)
- [Résultats qualitatifs](#résultats-qualitatifs)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Métriques calculées](#métriques-calculées)
- [Documentation complémentaire](#documentation-complémentaire)
- [Licence](#licence)

---

## Aperçu

L'idée centrale : remplacer le déroulement polaire uniforme de Daugman
par une grille de rééchantillonnage construite à partir de **512
landmarks** prédits par un **GAT**, afin de mieux préserver la texture
iridienne lors de la transformation rectangulaire.

L'évaluation est conduite sur deux datasets standards :

- **CASIA-Iris-Distance** — acquisitions contrôlées à distance.
- **UBIRIS.v2** — acquisitions *in-the-wild* (à distance, en mouvement).

Tout le code (sauf les notebooks d'entraînement et le manuscrit PDF)
a été **refactorisé en modules thématiques** avec docstrings et
commentaires en français.

---

## Pipeline en 3 étapes

```
┌─────────────────┐    ┌──────────────────┐    ┌────────────────────┐
│  1. Entraîner   │ →  │   2. Inférer     │ →  │   3. Benchmarker   │
│   le modèle     │    │  les iris norm.  │    │   GAT vs Daugman   │
│  (notebooks/)   │    │   (inference/)   │    │       (src/)       │
└─────────────────┘    └──────────────────┘    └────────────────────┘
```

| Étape | Dossier | Contenu |
| --- | --- | --- |
| **1. Entraînement** | [`notebooks/`](notebooks/) | Notebooks Jupyter `training_casia.ipynb` et `training_ubiris.ipynb`. |
| **2. Inférence** | [`inference/`](inference/) | **10 modules thématiques** qui chargent le `.pth` entraîné et produisent les iris normalisés (LCHU + Daugman) + codes iris Gabor pour CASIA. |
| **3. Benchmark** | [`src/`](src/) | Pipeline modulaire LBP + ACP + métriques + figure de publication 6 panneaux. |

---

## Structure du projet

```
iris-recognition-gat-vs-daugman/
├── README.md                          # Ce fichier
├── LICENSE                            # MIT
├── requirements.txt                   # Dépendances Python
├── .gitignore
├── run.py                             # Point d'entrée du benchmark
│
├── src/                               # Étape 3 — benchmark modulaire
│   ├── config.py                      # Hyperparamètres centralisés
│   ├── preprocessing.py               # Chargement/redimensionnement
│   ├── features.py                    # LBP uniforme + statistiques
│   ├── evaluation.py                  # Métriques + filtrage adaptatif
│   ├── visualization.py               # Figure 6-panneaux (FR)
│   └── main.py                        # Orchestration
│
├── inference/                         # Étape 2 — inférence modulaire
│   ├── README.md                      # Doc spécifique inférence
│   ├── config.py                      # CASIA_CONFIG / UBIRIS_CONFIG
│   ├── model.py                       # U-Net + Transformer + GAT (2 variantes)
│   ├── datasets.py                    # CasiaInferenceDataset + UbirisDataset
│   ├── preprocessing.py               # CLAHE, paupière, brightness
│   ├── landmarks.py                   # Réorganisation en anneaux concentriques
│   ├── normalization.py               # LCHU + Daugman rubber-sheet
│   ├── visualization.py               # Overlays, ellipses, légendes
│   ├── iris_code.py                   # Codes Gabor 4800 bits (CASIA)
│   ├── run_casia.py                   # ▶ Pipeline complet CASIA
│   └── run_ubiris.py                  # ▶ Pipeline complet UBIRIS
│
├── notebooks/                         # Étape 1 — entraînement
│   ├── README.md
│   ├── training_casia.ipynb
│   └── training_ubiris.ipynb
│
├── figures/                           # Images d'illustration + résultats
│   ├── casia_sample.png               # Échantillon CASIA
│   ├── ubiris_sample.png              # Échantillon UBIRIS
│   ├── casia_qualitative_results.pdf  # Résultats visuels CASIA
│   └── ubiris_qualitative_results.pdf # Résultats visuels UBIRIS
│
├── docs/                              # Documentation détaillée
│   ├── methodology.md                 # Méthodologie LBP + ACP + filtrage
│   ├── architecture.md                # Architecture détaillée du modèle
│   ├── arch_v4_GAT.png                # Schéma d'architecture (utilisé en bannière)
│   └── arch_v4_new.pdf                # Schéma vectoriel haute déf.
│
└── paper/                             # Article scientifique
    └── README.md                      # Pointeur (manuscrit distribué hors dépôt)
```

---

## Datasets utilisés

<table>
  <tr>
    <td align="center">
      <img src="figures/casia_sample.png" width="280"/><br/>
      <b>CASIA-Iris-Distance</b><br/>
      Acquisition contrôlée à distance
    </td>
    <td align="center">
      <img src="figures/ubiris_sample.png" width="280"/><br/>
      <b>UBIRIS.v2</b><br/>
      Acquisitions <em>in-the-wild</em>
    </td>
  </tr>
</table>

---

## Résultats qualitatifs

Comparaison visuelle des normalisations LCHU (GAT) vs Daugman sur des
échantillons des deux datasets :

- 📄 [Résultats qualitatifs CASIA](figures/casia_qualitative_results.pdf)
- 📄 [Résultats qualitatifs UBIRIS](figures/ubiris_qualitative_results.pdf)

---

## Installation

### Pré-requis

- Python ≥ 3.9
- (Optionnel mais recommandé) GPU CUDA pour l'entraînement et l'inférence

### Étapes

```bash
# 1. Cloner le dépôt
git clone https://github.com/<ton-utilisateur>/iris-recognition-gat-vs-daugman.git
cd iris-recognition-gat-vs-daugman

# 2. Environnement virtuel
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# 3. Dépendances de base (benchmark seul)
pip install -r requirements.txt

# 4. (Optionnel) dépendances pour l'entraînement / inférence
pip install torch torchvision torch-geometric pillow
```

---

## Utilisation

### A. Benchmark biométrique (sans deep learning)

Utilise les iris déjà normalisés sur disque et compare GAT vs Daugman :

```bash
python run.py
```

⚠️ Adapter au préalable les chemins dans
[`src/config.py`](src/config.py) (`BASE_DIR`) et dans
[`src/main.py`](src/main.py) (dictionnaire `DATASETS`).

### B. Inférence sur images brutes

Génère les iris normalisés (LCHU + Daugman) à partir d'images d'œil
en utilisant le modèle GAT entraîné :

```bash
python -m inference.run_casia    # Pipeline complet CASIA (+ codes iris)
python -m inference.run_ubiris   # Pipeline UBIRIS (visualisations seules)
```

Pré-requis : avoir le `.pth` du modèle au chemin attendu par
[`inference/config.py`](inference/config.py) (constantes
`CASIA_CONFIG.model_path` et `UBIRIS_CONFIG.model_path`).

### C. Entraînement du modèle GAT

Ouvrir les notebooks dans Jupyter / VS Code :

- [`notebooks/training_casia.ipynb`](notebooks/training_casia.ipynb)
- [`notebooks/training_ubiris.ipynb`](notebooks/training_ubiris.ipynb)

Chaque notebook commence par une cellule markdown qui résume
l'architecture entraînée et les sorties produites.

---

## Métriques calculées

| Sigle | Nom français | Définition |
| --- | --- | --- |
| **AUC** | Aire sous la courbe ROC | Capacité globale de séparation. |
| **EER / TEE** | Taux d'égale erreur | Point où TFA = TFR. |
| **TAR** | Taux de vraie acceptation | Fraction de paires authentiques acceptées. |
| **TRR** | Taux de vrai rejet | Fraction de paires imposteurs rejetées. |
| **FAR / TFA** | Taux de fausse acceptation | 1 − TRR. |
| **FRR / TFR** | Taux de faux rejet | 1 − TAR. |
| **D-prime** | D' | Séparabilité statistique des distributions. |
| **DI** | Indice de décidabilité | Variante de D' sur les distances. |

La **figure de publication 6-panneaux** générée contient :

- (a) Histogramme GAT (authentique vs imposteur)
- (b) Histogramme Daugman (authentique vs imposteur)
- (c) Boxplots comparatifs
- (d) CDFs lissées
- (e) Courbes ROC
- (f) Analyse TFA/TFR avec point TEE annoté

---

## Documentation complémentaire

- 📘 [Méthodologie détaillée](docs/methodology.md) — LBP, ACP, filtrage adaptatif.
- 🧠 [Architecture du modèle](docs/architecture.md) — U-Net + Transformer + GAT.
- 📄 [Article scientifique](paper/README.md) — pointeur (manuscrit distribué hors dépôt).
- 📓 Notebooks d'entraînement : [CASIA](notebooks/training_casia.ipynb) · [UBIRIS](notebooks/training_ubiris.ipynb)
- 🔬 [README inférence](inference/README.md) — détail des 10 modules.

---

## Licence

Distribué sous licence **MIT** — voir [LICENSE](LICENSE).
