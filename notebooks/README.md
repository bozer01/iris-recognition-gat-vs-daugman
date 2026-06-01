# Notebooks d'entraînement

Ce dossier contient les notebooks Jupyter utilisés pour entraîner le
modèle GAT (`IrisMorphNet_GNN`) sur chacun des deux datasets :

| Fichier | Dataset | Description |
| --- | --- | --- |
| [`training_casia.ipynb`](training_casia.ipynb) | CASIA-Iris-Distance | Entraînement du U-Net + Transformer + GAT pour la détection des landmarks iris/pupille. |
| [`training_ubiris.ipynb`](training_ubiris.ipynb) | UBIRIS.v2 | Entraînement équivalent sur le dataset UBIRIS.v2 (images "in-the-wild"). |

## Pré-requis

```bash
pip install -r ../requirements.txt
pip install torch torch-geometric  # Backend deep learning
```

> **Note** : ces notebooks nécessitent un GPU CUDA pour un temps de
> calcul raisonnable. Sur CPU, prévoir plusieurs heures par époque.

## Sorties produites

Chaque notebook produit un fichier `.pth` (poids du modèle) qui est
ensuite consommé par les scripts du dossier [`../inference/`](../inference/).
