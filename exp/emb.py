import os

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


def dev():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# среднее по токенам окна; mode: head - начало текста, mid - середина
@torch.no_grad()
def embed(texts, name, cut=512, mode="head", bs=32):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModel.from_pretrained(name).to(dev()).eval()
    if mode == "mid":
        texts = [t[len(t) // 2:] if len(t) > 4000 else t for t in texts]
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], truncation=True, max_length=cut, padding=True, return_tensors="pt").to(dev())
        h = m(**b).last_hidden_state
        w = b.attention_mask.unsqueeze(-1).to(h.dtype)
        out.append((h * w).sum(1) / w.sum(1))
    return torch.cat(out).float().cpu().numpy()


def get(df, name, cut=512, mode="head"):
    os.makedirs("exp/cache", exist_ok=True)
    tag = f"exp/cache/{name.split('/')[-1]}_{cut}_{mode}.npy"
    if not os.path.exists(tag):
        np.save(tag, embed(list(df.text.values), name, cut, mode))
    return np.load(tag)
