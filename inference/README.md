# Inférence — Normalisation GAT (LCHU) + Daugman

Module modulaire qui charge le modèle GAT entraîné, prédit les landmarks
iris/pupille sur une image d'œil et produit les deux versions normalisées :

- **LCHU** (méthode proposée) — grille adaptative basée sur les 512
  landmarks GAT.
- **Daugman** (référence) — *rubber sheet* polaire entre les cercles
  ajustés pupille / iris.

## Structure modulaire (refactorisée)

```
inference/
├── __init__.py
├── config.py           # CASIA_CONFIG, UBIRIS_CONFIG (chemins + hyperparamètres)
├── model.py            # Architecture U-Net + Transformer + GAT (2 variantes)
├── datasets.py         # CasiaInferenceDataset, UbirisDataset
├── preprocessing.py    # CLAHE, étirement de luminosité, détection paupière
├── landmarks.py        # Réorganisation des landmarks en anneaux concentriques
├── normalization.py    # LCHU (champ u,v) + Daugman rubber-sheet + métriques
├── visualization.py    # Overlays, ellipses, légendes matplotlib
├── iris_code.py        # Extraction de codes iris Gabor (4800 bits) — CASIA
├── run_casia.py        # ▶ Pipeline complet CASIA (entry point)
└── run_ubiris.py       # ▶ Pipeline complet UBIRIS (entry point)
```

## Architecture du modèle

| Composant | Fichier | Rôle |
| --- | --- | --- |
| `DoubleConv`, `Down`, `Up` | [`model.py`](model.py) | Briques U-Net (encodeur/décodeur). |
| `TransformerBlock` | [`model.py`](model.py) | Bottleneck pour dépendances longues. |
| `SoftArgmax2D` | [`model.py`](model.py) | Extraction continue des coordonnées des landmarks. |
| `LandmarkGAT` | [`model.py`](model.py) | 2 couches GATConv qui produisent un delta de correction. |
| `GeometricPostProcessing` | [`model.py`](model.py) | Régularise rayons et angles finaux. |
| `IrisMorphNetCasia` | [`model.py`](model.py) | Version CASIA (GAT 5 canaux + graphe en anneaux 8×64 + diagonales). |
| `IrisMorphNetUbiris` | [`model.py`](model.py) | Version UBIRIS (GAT 2 canaux + graphe linéaire + clamp image). |

## Différences CASIA vs UBIRIS

| Aspect | CASIA | UBIRIS |
| --- | --- | --- |
| Dimensions d'entrée | 480 × 640 | 300 × 400 |
| LandmarkGAT in_c | 5 (x, y + 3 polaires) | 2 (x, y) |
| Graphe des landmarks | Anneaux 8×64 + diagonales | Linéaire circulaire 1D |
| Buffers `edge_index_ring` et `polar_feat` | ✅ | ❌ |
| Clamp aux dimensions image | ❌ | ✅ |
| Extraction code iris Gabor (4800 bits) | ✅ | ❌ |
| Visualisation | 3 × 4 panneaux | 2 × 4 panneaux |

## Utilisation

### 1. Adapter la configuration

Édite [`config.py`](config.py) et renseigne :
- `CASIA_CONFIG.base_dir` et `.model_path`
- `UBIRIS_CONFIG.base_dir` et `.model_path`

### 2. Lancer l'inférence

Depuis la racine du projet :

```bash
python -m inference.run_casia    # Pipeline complet CASIA (+ codes iris)
python -m inference.run_ubiris   # Pipeline UBIRIS (visualisations seules)
```

### 3. Dépendances supplémentaires

En plus du `requirements.txt` racine :

```bash
pip install torch torchvision torch-geometric pillow
```

## Pré-requis : modèles `.pth`

Les poids des modèles sont produits par les notebooks de
[`../notebooks/`](../notebooks/) :

- `training_casia.ipynb` → `CasiaModelV4.pth`
- `training_ubiris.ipynb` → `N_lmk512_geom_postproc.pth`

Placer ensuite ces fichiers aux chemins indiqués dans `config.py`.

## Sorties produites

| Sortie | Emplacement | Format |
| --- | --- | --- |
| Iris normalisé LCHU | Mémoire / figure matplotlib | RGB Hn×Wn (par défaut 600×1500) |
| Iris normalisé Daugman | Idem | RGB Hn×Wn |
| Codes iris (CASIA) | `<output_dir>/code_iris_*.json` | JSON (hash, ratio, full_array) |
| Codes binaires (CASIA) | `<output_dir>/binary_codes/*.npy` | uint8 (4800 bits) |
| Visualisation qualitative | Affichage matplotlib | Grille 2×4 ou 3×4 |
