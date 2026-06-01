# Architecture du modèle GAT (IrisMorphNet_GNN)

![Architecture GAT](arch_v4_GAT.png)

Version vectorielle haute résolution : [`arch_v4_new.pdf`](arch_v4_new.pdf).

## Vue d'ensemble

Le modèle propose une chaîne hybride **CNN + Transformer + Graph Attention Network**
pour produire des landmarks iris/pupille géométriquement cohérents,
puis utiliser ces landmarks pour réaliser une **normalisation adaptative
(LCHU)** plus fidèle à la texture que le *rubber sheet* de Daugman.

## Composants

### 1. Encodeur U-Net (entrée 4 canaux)

- Entrées : **RGB** + canal **iris_edge** (carte de contour binaire).
- Sortie : tenseur de caractéristiques multi-échelle.

### 2. Heads spécialisées

| Head | Sortie | Rôle |
| --- | --- | --- |
| **seg** | masques iris / pupille | segmentation pixel-wise. |
| **flow** | déplacements 2D | corrections locales des landmarks. |
| **contour** | carte de contour | régularise la frontière iris. |
| **heatmaps** + SoftArgmax2D | positions initiales des landmarks | initialisation continue, différentiable. |

### 3. Bloc Transformer

Raffine les caractéristiques spatiales avant la régression des landmarks.

### 4. GAT résiduel

- **Graphe** : 8 anneaux × 64 points = **512 nœuds**.
- **Arêtes** : voisins circulaires + radiaux + diagonales.
- **Features d'entrée** : 5D = `(x, y)` + 3 features polaires.
- **Sortie** : positions corrigées des 512 landmarks.

### 5. Post-traitement géométrique

Ajustement final basé sur des contraintes de régularité radiale
(applied à la fois à l'entraînement et à l'inférence).

## Normalisations finales

- **LCHU** : grille de rééchantillonnage construite à partir des
  landmarks GAT, adaptative à la géométrie locale.
- **Daugman *rubber sheet*** : référence basée uniquement sur les
  cercles ajustés pupille/iris.

Les deux variantes sont produites simultanément par les scripts du
dossier [`../inference/`](../inference/).
