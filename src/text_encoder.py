import torch
import torch.nn as nn
import open_clip
from typing import List

class OpenCLIPTextEncoder(nn.Module):
    def __init__(self, model_name: str, pretrained: str, device: str = "cuda"):
        super().__init__()
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        tokenizer = open_clip.get_tokenizer(model_name)
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

        # Freeze
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        txt = self.model.encode_text(tokens)
        txt = txt / (txt.norm(dim=-1, keepdim=True) + 1e-8)
        return txt

class CONCHStubTextEncoder(nn.Module):
    """
    Replace this with your actual CONCH loading if you have weights.
    Keep the same .encode() API.
    """
    def __init__(self, embed_dim: int = 1024, device: str = "cuda"):
        super().__init__()
        self.embed_dim = embed_dim
        self.device = device

    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        # Deterministic stub (NOT for real experiments)
        torch.manual_seed(0)
        out = torch.randn(len(texts), self.embed_dim, device=self.device)
        out = out / (out.norm(dim=-1, keepdim=True) + 1e-8)
        return out
