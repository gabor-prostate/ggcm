import os
import yaml
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, cohen_kappa_score, f1_score
from tqdm import tqdm

from src.data import WSIFeatureDataset
from src.model import MorphoSemanticGG
from src.text_encoder import OpenCLIPTextEncoder, CONCHStubTextEncoder

def load_anchors(path):
    with open(path, "r") as f:
        obj = json.load(f)
    return obj["anchors"]

def compute_metrics(y_true, y_pred, y_prob, num_classes):
    # Multi-class AUC (OvR)
    auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
    ck = cohen_kappa_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    return auc, ck, f1

def main(cfg_path="configs/default.yaml", checkpoint_path="checkpoints/best.pt"):

    # Load config
    cfg = yaml.safe_load(open(cfg_path, "r"))
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_cfg = ckpt["cfg"]

    # Dataset
    test_ds = WSIFeatureDataset(cfg["data"]["test_csv"])
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    # Load concept anchors
    anchors = load_anchors(cfg["text"]["anchors_path"])

    # Load text encoder
    if cfg["text"]["encoder"] == "openclip":
        text_enc = OpenCLIPTextEncoder(
            cfg["text"]["model_name"],
            cfg["text"]["pretrained"],
            device=str(device)
        )
        T_embed = text_enc.encode(anchors)
        d = T_embed.shape[-1]
    else:
        d = cfg["data"]["feature_dim"]
        text_enc = CONCHStubTextEncoder(embed_dim=d, device=str(device))
        T_embed = text_enc.encode(anchors)

    T_embed = T_embed.to(device)

    # Build model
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

    model.load_state_dict(ckpt["model"])
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            Z = batch["Z"].squeeze(0).to(device)   # [N,d]
            P = batch["P"].squeeze(0).to(device)   # [N,2]
            y = batch["y"].item()

            # IMPORTANT:
            # Replace this placeholder with real gabor descriptors
            Dg = cfg["model"]["gabor"]["T"] * cfg["model"]["gabor"]["F"]
            gabor_sel = torch.zeros(cfg["model"]["M"], Dg, device=device)

            out = model(Z, P, gabor_sel, T_embed)

            logits = out["logits"]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

            pred = np.argmax(probs)

            all_labels.append(y)
            all_preds.append(pred)
            all_probs.append(probs)

    all_probs = np.vstack(all_probs)

    auc, ck, f1 = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        all_probs,
        cfg["data"]["num_classes"]
    )

    print("\n===== Evaluation Results =====")
    print(f"AUC: {auc:.4f}")
    print(f"F1-score (macro): {f1:.4f}")
    print(f"Cohen's Kappa: {ck:.4f}")
    print("==============================")

if __name__ == "__main__":
    main()
