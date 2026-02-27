import os, yaml, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import WSIFeatureDataset
from src.model import MorphoSemanticGG
from src.text_encoder import OpenCLIPTextEncoder, CONCHStubTextEncoder
from src.gabor import build_gabor_kernels, gabor_descriptor
import numpy as np

def load_anchors(path: str):
    with open(path, "r") as f:
        obj = json.load(f)
    return obj["anchors"]

@torch.no_grad()
def compute_gabors_for_selected_patches(selected_indices, patch_bank_gray, kernels):
    # If you use precomputed features only, you should also precompute gabors per patch.
    # This helper is here mainly for patch-mode; in feature-mode, store gabor descriptors to disk.
    g = []
    for idx in selected_indices:
        g.append(gabor_descriptor(patch_bank_gray[idx], kernels))
    return torch.from_numpy(np.stack(g)).float()

def main(cfg_path="configs/default.yaml"):
    cfg = yaml.safe_load(open(cfg_path, "r"))
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg["seed"])

    train_ds = WSIFeatureDataset(cfg["data"]["train_csv"])
    val_ds = WSIFeatureDataset(cfg["data"]["val_csv"])
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)  # slide-level
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    # Text encoder
    anchors = load_anchors(cfg["text"]["anchors_path"])
    if cfg["text"]["encoder"] == "openclip":
        text_enc = OpenCLIPTextEncoder(cfg["text"]["model_name"], cfg["text"]["pretrained"], device=str(device))
        d = None
        T_embed = text_enc.encode(anchors)  # [K,d]
        d = T_embed.shape[-1]
    else:
        d = cfg["data"]["feature_dim"]
        text_enc = CONCHStubTextEncoder(embed_dim=d, device=str(device))
        T_embed = text_enc.encode(anchors)

    T_embed = T_embed.to(device)

    model = MorphoSemanticGG(
        d=d,
        num_classes=cfg["data"]["num_classes"],
        M=cfg["model"]["M"],
        K=len(anchors),
        k_nn=cfg["model"]["k_nn"],
        tau_p=cfg["model"]["tau_p"],
        tau_g=cfg["model"]["tau_g"],
        L=cfg["model"]["L"]
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    criterion = nn.CrossEntropyLoss()

    os.makedirs(cfg["train"]["save_dir"], exist_ok=True)
    best_val = -1.0
    patience = cfg["train"]["early_stop_patience"]
    bad = 0

    # NOTE: For feature-mode, you should precompute gabor descriptors for each patch and load them like coords.
    # For now, we approximate by using zeros -> please replace with real gabor descriptors stored per patch.
    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            Z = batch["Z"].squeeze(0).to(device)     # [N,d]
            P = batch["P"].squeeze(0).to(device)     # [N,2]
            y = batch["y"].to(device)

            # placeholder gabor for selected patches (replace with real per-patch gabor features)
            # quick approach: precompute gabors for all patches and load: G_full [N,Dg], then select idx.
            Dg = cfg["model"]["gabor"]["T"] * cfg["model"]["gabor"]["F"]
            gabor_sel = torch.zeros(cfg["model"]["M"], Dg, device=device)

            out = model(Z, P, gabor_sel, T_embed)
            logits = out["logits"].unsqueeze(0)
            loss = criterion(logits, y)

            opt.zero_grad()
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=float(loss.item()))

        # simple val accuracy
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                Z = batch["Z"].squeeze(0).to(device)
                P = batch["P"].squeeze(0).to(device)
                y = batch["y"].to(device)

                Dg = cfg["model"]["gabor"]["T"] * cfg["model"]["gabor"]["F"]
                gabor_sel = torch.zeros(cfg["model"]["M"], Dg, device=device)

                out = model(Z, P, gabor_sel, T_embed)
                pred = out["logits"].argmax().item()
                correct += int(pred == y.item())
                total += 1

        acc = correct / max(total, 1)
        if acc > best_val:
            best_val = acc
            bad = 0
            torch.save({"model": model.state_dict(), "cfg": cfg}, os.path.join(cfg["train"]["save_dir"], "best.pt"))
        else:
            bad += 1
            if bad >= patience:
                break

if __name__ == "__main__":
    main()
