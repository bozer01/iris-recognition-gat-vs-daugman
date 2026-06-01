"""
Module de configuration globale
================================

Centralise tous les hyperparamètres et chemins du système de
reconnaissance d'iris. Modifier cette classe permet d'ajuster
le comportement de l'ensemble du pipeline sans toucher au code.
"""


class Config:
    """
    Conteneur de configuration globale du pipeline.

    Attributes
    ----------
    BASE_DIR : str
        Répertoire racine où sont stockés les résultats et figures.
    LBP_RADIUS : int
        Rayon (en pixels) du voisinage circulaire utilisé par le LBP.
    LBP_POINTS : int
        Nombre de points échantillonnés sur le cercle LBP.
    LBP_METHOD : str
        Variante de LBP utilisée ('uniform' = motifs uniformes).
    IMG_HEIGHT, IMG_WIDTH : int
        Dimensions auxquelles les iris normalisés sont redimensionnés.
    FILTER_OUTLIERS : bool
        Active/désactive le filtrage adaptatif des scores aberrants.
    GENUINE_FILTER_PERCENTILE : float
        Percentile minimum à conserver pour les paires authentiques.
    IMPOSTOR_FILTER_PERCENTILE : float
        Percentile maximum à conserver pour les paires imposteurs.
    MIN_GENUINE_SCORE, MAX_IMPOSTOR_SCORE : float
        Seuils absolus de filtrage des scores.
    USE_PCA : bool
        Active la réduction de dimension par ACP.
    PCA_COMPONENTS : int
        Nombre de composantes principales retenues.
    USE_SCALING : bool
        Active la normalisation z-score des features.
    DISTANCE_METRIC : str
        Métrique de distance utilisée (par défaut : 'cosine').
    """

    # ---- Chemins ----
    BASE_DIR = r"C:\Users\Bozer\Desktop\ve\BD_Casia-distance"

    # ---- Paramètres LBP (Local Binary Patterns) ----
    LBP_RADIUS = 2
    LBP_POINTS = 8
    LBP_METHOD = "uniform"

    # ---- Paramètres image ----
    IMG_HEIGHT = 64
    IMG_WIDTH = 512

    # ---- Filtrage adaptatif des scores ----
    FILTER_OUTLIERS = True
    GENUINE_FILTER_PERCENTILE = 5
    IMPOSTOR_FILTER_PERCENTILE = 95
    MIN_GENUINE_SCORE = 0.3
    MAX_IMPOSTOR_SCORE = 0.42

    # ---- Réduction de dimension ----
    USE_PCA = True
    PCA_COMPONENTS = 15

    # ---- Normalisation des features ----
    USE_SCALING = True

    # ---- Métrique de comparaison ----
    DISTANCE_METRIC = "cosine"


# Instance globale unique : à importer dans les autres modules
config = Config()
