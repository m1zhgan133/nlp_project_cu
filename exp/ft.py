import json
import os
import sys
import time

sys.path.insert(0, "exp")

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from common import gens, load, logo
from emb import dev

NAME = "FacebookAI/xlm-roberta-base"
LAST = 11


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.m = AutoModel.from_pretrained(NAME, attn_implementation="eager")
        self.h = nn.Linear(768, 1)

    def forward(self, b):
        h = self.m(**b).last_hidden_state
        w = b.attention_mask.unsqueeze(-1).to(h.dtype)
        return self.h((h * w).sum(1) / w.sum(1))


@torch.no_grad()
def run(net, tok, texts, cut, bs):
    out = []
    net.eval()
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), truncation=True, max_length=cut, padding=True, return_tensors="pt")
        out.append(net(b.to(next(net.parameters()).device)).squeeze(-1).float().cpu().numpy())
    return np.concatenate(out)


# дообучаем только последний слой энкодера и голову, остальное заморожено
def fit_score(df, tr, te, ep=1, lr=5e-5, bs=16, cut=256, cw=3.0):
    torch.manual_seed(0)
    d = dev()
    tok = AutoTokenizer.from_pretrained(NAME)
    net = Net().to(d)
    tail = list(net.m.encoder.layer[LAST].parameters()) + list(net.h.parameters())
    for p in net.parameters():
        p.requires_grad_(False)
    for p in tail:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(tail, lr=lr)
    w = torch.tensor(cw).to(d)
    txt, lab = df.text.values, df.label.values
    order = np.array(tr)
    for e in range(ep):
        np.random.default_rng(e).shuffle(order)
        net.train()
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            b = tok(list(txt[idx]), truncation=True, max_length=cut, padding=True, return_tensors="pt").to(d)
            y = torch.tensor(lab[idx]).float().unsqueeze(1).to(d)
            loss = nn.functional.binary_cross_entropy_with_logits(net(b), y, pos_weight=w)
            loss.backward()
            opt.step()
            opt.zero_grad()
    return run(net, tok, df.text.values[te], cut, 32)


if __name__ == "__main__":
    df = load()
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    res = {}
    for g in gens(df):
        t = time.time()
        res.update(logo(df, lambda tr, te: fit_score(df, tr, te, ep=ep), [g]))
        print(g, {k: round(v, 3) for k, v in res[g].items()}, round(time.time() - t), "s", flush=True)

    json.dump(res, open("results/ft_logo.json", "w"), indent=1)
    m = np.mean([v["tpr_at_fpr_1pct"] for v in res.values()])
    print("mean tpr1", m.round(3), flush=True)
