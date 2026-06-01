# Notes méthodologiques

## 1. Normalisation des iris

Les images d'iris sont rectifiées sous forme rectangulaire (anneau iridien
→ rectangle polaire) selon deux méthodes :

- **GAT** *(Geometric Active Templates / LCHU)* : adapte la grille de
  rééchantillonnage à la courbure locale du contour iris-sclère pour
  préserver davantage la texture.
- **Daugman *rubber sheet*** : référence classique, transformation polaire
  uniforme entre les contours pupille/iris.

Toutes les images normalisées sont redimensionnées à **64 × 512**.

## 2. Local Binary Patterns (LBP)

Pour chaque pixel central, on échantillonne `P = 8` voisins répartis
uniformément sur un cercle de rayon `R = 2` pixels, puis on construit
un code binaire par seuillage `voisin >= centre`.

En mode **uniforme**, on compte le nombre de transitions 0↔1 sur le motif
circulaire :

- **≤ 2 transitions** → valeur = nombre de bits à 1 (motif uniforme).
- **> 2 transitions** → étiquette spéciale `n_points + 1`.

Cela donne `P + 2 = 10` classes de motifs.

## 3. Vecteur de caractéristiques

Le vecteur final de dimension **17** combine :

- **10 bins** : histogramme LBP normalisé.
- **7 statistiques globales** :
  - moyenne, écart-type, médiane de l'image,
  - moyenne, écart-type, skewness, kurtosis du LBP.

## 4. Comparaison

- **Normalisation z-score** des features (ajustée sur le train).
- **ACP** : projection sur 15 composantes principales.
- **Distance** : similarité cosinus → `sim = 1 - distance`.

## 5. Évaluation biométrique

Pour chaque paire (i, j) avec i ≠ j :

- **Authentique** si `subject_id[i] == subject_id[j]`,
- **Imposteur** sinon.

Les métriques calculées sont :

- **AUC** : aire sous la courbe ROC,
- **EER** : intersection FAR/FRR,
- **TAR / TRR / FAR / FRR / Accuracy** au seuil de décision,
- **D-prime** : `(μ_g − μ_i) / sqrt((σ_g² + σ_i²) / 2)`,
- **DI** : indice de décidabilité sur les distances.

## 6. Filtrage adaptatif

L'algorithme essaie plusieurs combinaisons de percentiles (du plus strict
au plus permissif) ainsi que des seuils absolus
(`MIN_GENUINE_SCORE`, `MAX_IMPOSTOR_SCORE`) afin de retirer les paires
clairement aberrantes tout en garantissant un nombre minimal d'échantillons.

Si même la version la plus permissive échoue, on bascule sur une stratégie
de repli : on garde les meilleures paires authentiques et les pires paires
imposteurs.
