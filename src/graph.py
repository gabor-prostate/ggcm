import numpy as np
from sklearn.neighbors import NearestNeighbors

def spatial_sim(p, q, tau_p: float) -> float:
    d2 = np.sum((p - q) ** 2)
    return np.exp(-d2 / (tau_p + 1e-8))

def gabor_sim(g1, g2, tau_g: float) -> float:
    d2 = np.sum((g1 - g2) ** 2)
    return np.exp(-d2 / (tau_g + 1e-8))

def build_adjacency(coords: np.ndarray, gabors: np.ndarray, k_nn: int, tau_p: float, tau_g: float) -> np.ndarray:
    """
    coords: [M,2]
    gabors: [M,Dg]
    returns A: [M,M]
    """
    M = coords.shape[0]
    nbrs = NearestNeighbors(n_neighbors=min(k_nn+1, M), algorithm="auto").fit(coords)
    dists, inds = nbrs.kneighbors(coords)

    A = np.zeros((M, M), dtype=np.float32)
    for m in range(M):
        for idx in inds[m][1:]:  # skip itself
            w = spatial_sim(coords[m], coords[idx], tau_p) * gabor_sim(gabors[m], gabors[idx], tau_g)
            A[m, idx] = w

    # row-normalize: D^{-1} A
    row_sum = A.sum(axis=1, keepdims=True) + 1e-8
    A_tilde = A / row_sum
    return A_tilde
