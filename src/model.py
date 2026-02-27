import json
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple

from .irm import SimpleIRMSelector
from .graph import build_adjacency

class MorphoSemanticGG(nn.Module):
    def __init__(self, d: int, num_classes: int, M: int, K: int, k_nn: int, tau_p: float, tau_g: float, L: int):
        super().__init__()
        self.M = M
        self.K = K
        self.k_nn = k_nn
        self.tau_p = tau_p
        self.tau_g = tau_g
        self.L = L

        self.irm = SimpleIRMSelector(d=d, M=M)
        self.classifier = nn.Linear(K, num_classes)

    @staticmethod
    def cosine_sim(Z: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        # Z: [M,d], T: [K,d] -> S: [M,K]
        Z = Z / (Z.norm(dim=-1, keepdim=True) + 1e-8)
        T = T / (T.norm(dim=-1, keepdim=True) + 1e-8)
        return Z @ T.t()

    def forward(
        self,
        Z_full: torch.Tensor,            # [N,d]
        coords_full: torch.Tensor,        # [N,2]
        gabor_sel: torch.Tensor,          # [M,Dg] computed outside for selected patches
        T_embed: torch.Tensor             # [K,d] concept embeddings
    ) -> Dict[str, torch.Tensor]:

        Z_sel, idx = self.irm(Z_full)                 # [M,d], [M]
        coords_sel = coords_full[idx]                 # [M,2]

        # semantic evidence S: [M,K]
        S = self.cosine_sim(Z_sel, T_embed)           # [M,K]

        # adjacency from coords_sel + gabor_sel (numpy for simplicity)
        A_tilde = build_adjacency(
            coords=coords_sel.detach().cpu().numpy(),
            gabors=gabor_sel.detach().cpu().numpy(),
            k_nn=self.k_nn, tau_p=self.tau_p, tau_g=self.tau_g
        )
        A = torch.from_numpy(A_tilde).to(Z_sel.device)  # [M,M]

        # propagate semantic evidence: S^(L) = (A^L) S
        S_prop = S
        for _ in range(self.L):
            S_prop = A @ S_prop                        # [M,K]

        # soft aggregation per concept
        alpha = torch.softmax(S_prop, dim=0)            # over patches: [M,K]
        e = torch.sum(alpha * S_prop, dim=0)            # [K]

        logits = self.classifier(e)                     # [C]
        return {"logits": logits, "e": e, "S": S, "S_prop": S_prop, "idx": idx}
