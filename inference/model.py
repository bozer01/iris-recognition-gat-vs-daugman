"""
Architecture neuronale IrisMorphNet_GNN
========================================

Modèle hybride **U-Net + Transformer + GAT** :

  1. Encodeur U-Net (4 canaux : RGB + iris_edge).
  2. Goulot Transformer pour des dépendances globales.
  3. Décodeur U-Net avec connexions résiduelles.
  4. Heads spécialisées (segmentation, flow, contour, heatmaps).
  5. *SoftArgmax2D* différentiable pour extraire les positions initiales
     des landmarks à partir des heatmaps.
  6. **LandmarkGAT** résiduel qui corrige les positions à l'aide d'un
     graphe sur les anneaux d'iris.
  7. *GeometricPostProcessing* qui régularise les rayons et les angles
     finaux pour garantir une géométrie cohérente.

Le modèle existe en deux variantes (toutes deux dans ce fichier) :

  * :class:`IrisMorphNetCasia` — version CASIA : GAT 5 canaux + graphe
    en anneaux 8×64 avec diagonales + buffers de features polaires.
  * :class:`IrisMorphNetUbiris` — version UBIRIS : GAT 2 canaux + graphe
    linéaire simple + clamp aux dimensions de l'image.

Les sous-modules communs (`DoubleConv`, `Down`, `Up`, `TransformerBlock`,
`SoftArgmax2D`) sont partagés entre les deux variantes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


# ===================================================================
#                BLOCS U-NET (communs)
# ===================================================================
class DoubleConv(nn.Module):
    """Bloc convolutif double avec BatchNorm + ReLU + Dropout2d."""

    def __init__(self, in_c: int, out_c: int, dropout_rate: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_rate),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    """Étage descendant U-Net : MaxPool puis DoubleConv."""

    def __init__(self, in_c: int, out_c: int, dropout_rate: float = 0.15):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_c, out_c, dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Étage ascendant U-Net : ConvTranspose, padding, skip-connection."""

    def __init__(self, in_c: int, out_c: int, dropout_rate: float = 0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, 2, stride=2)
        self.conv = DoubleConv(in_c, out_c, dropout_rate)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Padding pour aligner les dimensions avec la skip-connection
        dy = skip.size(2) - x.size(2)
        dx = skip.size(3) - x.size(3)
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


# ===================================================================
#               TRANSFORMER (bottleneck)
# ===================================================================
class TransformerBlock(nn.Module):
    """Encodeur Transformer appliqué sur la carte spatiale aplatie."""

    def __init__(self, d_model: int, nhead: int, nlayers: int,
                 dropout_rate: float = 0.25):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dropout=dropout_rate, batch_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        flat = x.flatten(2).permute(0, 2, 1)   # [B, H*W, C]
        out = self.enc(flat)
        return out.permute(0, 2, 1).reshape(B, C, H, W)


# ===================================================================
#                SOFTARGMAX (continu, différentiable)
# ===================================================================
class SoftArgmax2D(nn.Module):
    """Extrait les positions (x, y) des maxima d'une heatmap de manière
    continue/différentiable (soft-argmax pondéré par softmax)."""

    def __init__(self, beta: float = 100.0):
        super().__init__()
        self.beta = float(beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, H, W = x.shape
        x = F.softmax(x.view(B, N, -1) * self.beta, dim=-1).view(B, N, H, W)
        gy, gx = torch.meshgrid(
            torch.linspace(0, H - 1, H, device=x.device),
            torch.linspace(0, W - 1, W, device=x.device),
            indexing="ij",
        )
        ex = (x * gx[None, None]).sum(dim=(-2, -1))
        ey = (x * gy[None, None]).sum(dim=(-2, -1))
        return torch.stack([ex, ey], dim=-1)  # [B, N, 2]


# ===================================================================
#               GRAPHES ET FEATURES POLAIRES (pour le GAT)
# ===================================================================
def make_ring_lattice_graph(n_rings: int = 8, n_pts_per_ring: int = 64,
                            device=None, diagonals: bool = True) -> torch.Tensor:
    """Graphe en anneaux concentriques (utilisé par CASIA).

    Connexions :
      - intra-anneau (circulaire),
      - inter-anneaux (radial),
      - optionnellement diagonales entre anneaux adjacents.
    """
    def idx(r, a): return r * n_pts_per_ring + a

    E = []
    for r in range(n_rings):                       # intra-anneau
        for a in range(n_pts_per_ring):
            a2 = (a + 1) % n_pts_per_ring
            E += [[idx(r, a), idx(r, a2)], [idx(r, a2), idx(r, a)]]
    for r in range(n_rings - 1):                   # inter-anneaux
        for a in range(n_pts_per_ring):
            E += [[idx(r, a), idx(r + 1, a)], [idx(r + 1, a), idx(r, a)]]
            if diagonals:
                ap = (a + 1) % n_pts_per_ring
                am = (a - 1) % n_pts_per_ring
                E += [
                    [idx(r, a), idx(r + 1, ap)], [idx(r + 1, ap), idx(r, a)],
                    [idx(r, a), idx(r + 1, am)], [idx(r + 1, am), idx(r, a)],
                ]
    return torch.tensor(E, dtype=torch.long, device=device).t().contiguous()


def make_linear_landmark_graph(n: int, device=None) -> torch.Tensor:
    """Graphe linéaire circulaire 1D (utilisé par UBIRIS)."""
    edges = []
    for i in range(n):
        edges.append([i, (i + 1) % n])
        edges.append([(i + 1) % n, i])
    return torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()


def build_polar_features(n_rings: int = 8, n_pts_per_ring: int = 64) -> torch.Tensor:
    """Features polaires (nr, cos θ, sin θ) pour chaque landmark (CASIA)."""
    feats = []
    for r in range(n_rings):
        nr = r / (n_rings - 1) if n_rings > 1 else 0.0
        for a in range(n_pts_per_ring):
            th = 2 * np.pi * a / n_pts_per_ring
            feats.append([nr, np.cos(th), np.sin(th)])
    return torch.tensor(feats, dtype=torch.float32)


# ===================================================================
#                       LANDMARK GAT (résiduel)
# ===================================================================
class LandmarkGAT(nn.Module):
    """Deux couches GATConv qui prédisent un *delta* à appliquer aux
    positions des landmarks. La somme `landmarks + delta` est ensuite
    régularisée par :class:`GeometricPostProcessing`."""

    def __init__(self, in_c: int = 2, hid_c: int = 16, out_c: int = 2):
        super().__init__()
        self.gat1 = GATConv(in_c, hid_c, heads=4, concat=True, dropout=0.1)
        self.gat2 = GATConv(hid_c * 4, out_c, heads=1, concat=False, dropout=0.1)

    def forward(self, node_feat: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gat1(node_feat, edge_index))
        return self.gat2(x, edge_index)


# ===================================================================
#                  POST-PROCESSING GÉOMÉTRIQUE
# ===================================================================
class GeometricPostProcessing(nn.Module):
    """Régularise les landmarks vers une forme polaire 'idéale'.

    Pour chaque anneau, on déduit un rayon de base à partir de la moyenne
    des distances au centre, puis on l'ajuste via un MLP. Les angles sont
    également affinés par un second MLP, avec une amplitude maximale de
    ±0.1 radian.

    Parameters
    ----------
    n_rings, n_pts_per_ring : int
        Définissent la grille polaire (par défaut 8 × 64 = 512 points).
    clamp_image_shape : tuple[int, int] or None
        Si fourni, ``(H, W)``, les coordonnées finales sont clamp dans
        ``[0, W-1] × [0, H-1]`` (utile pour UBIRIS).
    """

    def __init__(self, n_rings: int = 8, n_pts_per_ring: int = 64,
                 clamp_image_shape: tuple | None = None):
        super().__init__()
        self.n_rings = n_rings
        self.n_pts_per_ring = n_pts_per_ring
        self.clamp_image_shape = clamp_image_shape

        self.radius_net = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(),
            nn.Linear(32, n_rings), nn.Softplus(),
        )
        self.angle_net = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(),
            nn.Linear(32, n_rings * n_pts_per_ring), nn.Tanh(),
        )

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        B, N, _ = landmarks.shape
        device = landmarks.device

        refined = []
        for b in range(B):
            lmk = landmarks[b]
            center = lmk.mean(dim=0)

            # Rayons moyens par anneau (basés sur les landmarks bruts)
            lmk_reshaped = lmk.view(self.n_rings, self.n_pts_per_ring, 2)
            base_radii = torch.stack([
                torch.norm(lmk_reshaped[r] - center, dim=1).mean()
                for r in range(self.n_rings)
            ])

            radius_adj = self.radius_net(center.unsqueeze(0)).squeeze(0)
            angle_adj = self.angle_net(center.unsqueeze(0)).squeeze(0)
            angle_adj = angle_adj.view(self.n_rings, self.n_pts_per_ring)

            regular = []
            for r in range(self.n_rings):
                adj_radius = base_radii[r] * radius_adj[r]
                if self.clamp_image_shape is not None:
                    H, W = self.clamp_image_shape
                    adj_radius = torch.clamp(
                        adj_radius, min=5,
                        max=min(
                            center[0].item(), center[1].item(),
                            W - 1 - center[0].item(), H - 1 - center[1].item(),
                        ),
                    )
                for pt in range(self.n_pts_per_ring):
                    base_angle = 2 * np.pi * pt / self.n_pts_per_ring
                    adj_angle = base_angle + 0.1 * angle_adj[r, pt]
                    x = center[0] + adj_radius * torch.cos(adj_angle)
                    y = center[1] + adj_radius * torch.sin(adj_angle)
                    if self.clamp_image_shape is not None:
                        H, W = self.clamp_image_shape
                        x = torch.clamp(x, 0, W - 1)
                        y = torch.clamp(y, 0, H - 1)
                    regular.append(torch.stack([x, y]))

            refined.append(torch.stack(regular))
        return torch.stack(refined)


# ===================================================================
#                MODÈLE PRINCIPAL — BASE COMMUNE
# ===================================================================
class _IrisMorphNetBase(nn.Module):
    """Squelette U-Net + Transformer + heads partagé entre CASIA et UBIRIS."""

    def __init__(self, in_ch: int, n_cls: int, n_lmk: int):
        super().__init__()
        # Encoder
        self.inc = DoubleConv(in_ch, 64, 0.10)
        self.down1 = Down(64, 128, 0.15)
        self.down2 = Down(128, 256, 0.15)
        self.down3 = Down(256, 512, 0.15)
        self.down4 = Down(512, 1024, 0.20)
        # Bottleneck
        self.trans = TransformerBlock(1024, nhead=8, nlayers=2, dropout_rate=0.25)
        self.trans_drop = nn.Dropout(0.25)
        # Decoder
        self.up1 = Up(1024, 512, 0.15)
        self.up2 = Up(512, 256, 0.15)
        self.up3 = Up(256, 128, 0.10)
        self.up4 = Up(128, 64, 0.10)
        self.final_drop = nn.Dropout2d(0.10)
        # Heads
        self.seg_h = nn.Conv2d(64, n_cls, 1)
        self.flow_h = nn.Conv2d(64, 2, 1)
        self.cont_h = nn.Conv2d(64, 1, 1)
        self.lmk_h = nn.Conv2d(64, n_lmk, 1)
        self.soft = SoftArgmax2D(beta=100.0)

    def _encoder_decoder(self, x: torch.Tensor):
        """Calcule les features décodées (u4) et les heatmaps des landmarks."""
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x5 = self.trans_drop(self.trans(x5))
        u1 = self.up1(x5, x4)
        u2 = self.up2(u1, x3)
        u3 = self.up3(u2, x2)
        u4 = self.final_drop(self.up4(u3, x1))
        return u4


# ===================================================================
#         VARIANTE CASIA (GAT 5 canaux + graphe en anneaux)
# ===================================================================
class IrisMorphNetCasia(_IrisMorphNetBase):
    """Variante CASIA-Iris-Distance.

    Caractéristiques :
      * Entrée : 4 canaux (RGB + iris_edge).
      * LandmarkGAT à 5 canaux d'entrée (x, y + 3 features polaires).
      * Graphe en anneaux 8×64 + diagonales (registered comme buffer).
      * Pas de clamp aux dimensions de l'image.
    """

    def __init__(self, in_ch: int = 4, n_cls: int = 3,
                 n_rings: int = 8, n_pts_per_ring: int = 64):
        n_lmk = n_rings * n_pts_per_ring
        super().__init__(in_ch=in_ch, n_cls=n_cls, n_lmk=n_lmk)
        self.n_rings = n_rings
        self.n_pts_per_ring = n_pts_per_ring
        self.n_lmk = n_lmk

        self.lmk_gat = LandmarkGAT(in_c=5, hid_c=16, out_c=2)
        self.geom_postprocess = GeometricPostProcessing(
            n_rings=n_rings, n_pts_per_ring=n_pts_per_ring
        )

        # Buffers : graphe en anneaux + features polaires
        self.register_buffer(
            "edge_index_ring",
            make_ring_lattice_graph(n_rings, n_pts_per_ring,
                                     device=torch.device("cpu"), diagonals=True),
        )
        self.register_buffer(
            "polar_feat",
            build_polar_features(n_rings, n_pts_per_ring),
        )

    def forward(self, x: torch.Tensor,
                apply_geometric_postprocess: bool = True):
        u4 = self._encoder_decoder(x)
        seg = self.seg_h(u4)
        flow = self.flow_h(u4)
        contour = self.cont_h(u4)
        heat = self.lmk_h(u4)
        lmk_pred = self.soft(heat)

        # GAT résiduel avec features polaires concaténées (5 canaux d'entrée)
        edge_index = self.edge_index_ring.to(x.device)
        B = x.size(0)
        polar = self.polar_feat.unsqueeze(0).expand(B, -1, -1).to(x.device)
        node_in = torch.cat([lmk_pred, polar], dim=-1)  # [B, N, 5]
        gat_delta = torch.cat(
            [self.lmk_gat(node_in[b], edge_index).unsqueeze(0) for b in range(B)],
            dim=0,
        )
        gat_refined = lmk_pred + gat_delta

        final = self.geom_postprocess(gat_refined) if apply_geometric_postprocess else gat_refined
        return seg, flow, final, contour, heat


# ===================================================================
#         VARIANTE UBIRIS (GAT 2 canaux + graphe linéaire)
# ===================================================================
class IrisMorphNetUbiris(_IrisMorphNetBase):
    """Variante UBIRIS.v2 (modèle plus simple).

    Caractéristiques :
      * Entrée : 4 canaux (RGB + iris_edge).
      * LandmarkGAT à 2 canaux d'entrée (juste x, y).
      * Graphe linéaire circulaire 1D (recalculé à la volée).
      * Clamp des coordonnées aux dimensions de l'image en post-process.
    """

    def __init__(self, in_ch: int = 4, n_cls: int = 3, n_lmk: int = 512,
                 img_shape: tuple = (300, 400)):
        super().__init__(in_ch=in_ch, n_cls=n_cls, n_lmk=n_lmk)
        self.num_landmarks = n_lmk
        self.lmk_gat = LandmarkGAT(in_c=2, hid_c=16, out_c=2)
        self.geom_postprocess = GeometricPostProcessing(
            n_rings=8, n_pts_per_ring=64,
            clamp_image_shape=img_shape,
        )

    def forward(self, x: torch.Tensor,
                apply_geometric_postprocess: bool = True):
        u4 = self._encoder_decoder(x)
        seg = self.seg_h(u4)
        flow = self.flow_h(u4)
        contour = self.cont_h(u4)
        heat = self.lmk_h(u4)
        lmk_pred = self.soft(heat)

        # GAT résiduel sur graphe linéaire (2 canaux d'entrée)
        edge_index = make_linear_landmark_graph(self.num_landmarks, x.device)
        gat_refined = torch.cat([
            self.lmk_gat(lmk_pred[b], edge_index).unsqueeze(0)
            for b in range(x.size(0))
        ], dim=0)

        final = self.geom_postprocess(gat_refined) if apply_geometric_postprocess else gat_refined
        return seg, flow, final, contour, heat


# Alias rétro-compatible (le code d'origine importait ce nom)
IrisMorphNet_GNN_Enhanced = IrisMorphNetCasia
