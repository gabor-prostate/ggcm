import numpy as np
import cv2

def build_gabor_kernels(T: int, F: int, ksize: int, sigma: float, gamma: float, phi: float):
    kernels = []
    thetas = np.linspace(0, np.pi, T, endpoint=False)
    freqs = np.linspace(0.05, 0.25, F)  # simple frequency grid; adjust if needed
    for th in thetas:
        for fr in freqs:
            kern = cv2.getGaborKernel((ksize, ksize), sigma, th, 1.0/fr, gamma, phi, ktype=cv2.CV_32F)
            kernels.append(kern)
    return kernels

def gabor_descriptor(gray_patch: np.ndarray, kernels) -> np.ndarray:
    """
    gray_patch: [H,W] float32 in [0,1] (or standardized)
    returns: descriptor [D_g] where D_g = T*F
    """
    feats = []
    for k in kernels:
        resp = cv2.filter2D(gray_patch, cv2.CV_32F, k)
        energy = np.mean(resp * resp)
        feats.append(energy)
    g = np.array(feats, dtype=np.float32)
    norm = np.linalg.norm(g) + 1e-8
    return g / norm
