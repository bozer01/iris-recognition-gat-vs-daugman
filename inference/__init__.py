"""
Sous-paquet d'inférence — IrisMorphNet_GNN
============================================

Chaîne complète U-Net + Transformer + GAT qui produit, pour chaque image
d'œil :
  * un masque de segmentation iris/pupille,
  * 512 landmarks géométriquement cohérents,
  * deux versions de l'iris normalisé : **LCHU** (méthode adaptative
    basée sur les landmarks GAT) et **Daugman** (*rubber sheet*).

Le module est organisé en 10 fichiers thématiques (modèle, datasets,
normalisation, post-traitement, code iris, etc.) et exporte deux points
d'entrée prêts à l'emploi :

  >>> from inference import run_casia, run_ubiris
"""

__version__ = "1.0.0"
