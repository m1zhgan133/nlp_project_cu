import json
import sys

sys.path.insert(0, "exp")
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from common import lr, logo, oof, thr
from emb import get
from evaluate import evaluate
from feats import char, hand

UNSEEN = ["Mistral-7B-Instruct-v0.3", "Qwen2-72B-Instruct"]


# учим на tr, предсказываем te, порог берём на незнакомых генераторах внутри tr
def run(df, fit_score, tr, te):
    t = np.array(tr)
    sub = df.iloc[t].reset_index(drop=True)

    s, y = oof(sub, lambda a, b: fit_score(list(t[a]), list(t[b])))
    pred = pd.DataFrame({"id": df.id.values[te], "score": fit_score(list(tr), list(te))})
    pred["pred"] = (pred.score >= thr(s, y)).astype(int)
    return evaluate(df.iloc[te], pred, n_boot=0)


def short(r):
    out = {}
    for k in ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1"]:
        out[k] = round(r[k], 3)
    return out


def unseen(df, fit_score):
    gen = df.generator.values
    hum = np.where(gen == "human")[0]
    np.random.default_rng(0).shuffle(hum)

    tr = np.where(~np.isin(gen, UNSEEN + ["human"]))[0]
    tr = np.concatenate([tr, hum[::2]])
    te = np.concatenate([np.where(np.isin(gen, UNSEEN))[0], hum[1::2]])
    return run(df, fit_score, list(tr), list(te))


if __name__ == "__main__":
    df = pd.read_parquet("public.parquet").reset_index(drop=True)
    lab = df.label.values
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0, stratify=lab)
    tr, te = list(tr), list(te)

    X = char(df)
    H = hstack([X, csr_matrix(hand(df))])
    E = get(df, "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", 512)
    E = StandardScaler().fit_transform(E).astype(np.float32)

    methods = {
        "char_tfidf_c4": lr(X, lab, 4),
        "char_tfidf_c300": lr(X, lab, 300),
        "char_hand_c100": lr(H, lab, 100),
        "minilm_emb_c1": lr(csr_matrix(E), lab, 1),
    }

    res = {}
    for name, f in methods.items():
        g = logo(df, f)
        t1 = np.mean([v["tpr_at_fpr_1pct"] for v in g.values()])

        res[name] = {
            "split": short(run(df, f, tr, te)),
            "unseen": short(unseen(df, f)),
            "logo": {k: round(v["pr_auc"], 3) for k, v in g.items()},
            "logo_mean_tpr1": round(float(t1), 3),
        }
        print(name, res[name], flush=True)

    json.dump(res, open("results/methods.json", "w"), indent=1)
