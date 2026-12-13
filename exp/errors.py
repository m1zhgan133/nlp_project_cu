import json
import sys

sys.path.insert(0, "exp")
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from common import oof, thr
from evaluate import evaluate
from feats import char

COLS = ["id", "text", "generator", "lang", "length", "score"]


# учим на 80% выборки, на остальных 20% смотрим ошибки и метрики по длине и языку
if __name__ == "__main__":
    df = pd.read_parquet("public.parquet").reset_index(drop=True)
    lab = df.label.values
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0, stratify=lab)
    tr, te = list(tr), list(te)

    X = char(df)

    def fit_score(a, b):
        m = LogisticRegression(C=300, max_iter=3000, class_weight="balanced").fit(X[a], lab[a])
        return m.decision_function(X[b])

    s = fit_score(tr, te)

    t = np.array(tr)
    a, y = oof(df.iloc[t].reset_index(drop=True), lambda i, j: fit_score(list(t[i]), list(t[j])))
    p = (s >= thr(a, y)).astype(int)

    ev = df.iloc[te].reset_index(drop=True)
    pred = pd.DataFrame({"id": ev.id, "score": s, "pred": p})
    res = evaluate(ev, pred, n_boot=0)
    ev["score"] = s

    def cut(d):
        out = []
        for _, r in d.iterrows():
            row = r.to_dict()
            row["text"] = row["text"][:300]
            out.append(row)
        return out

    fp = ev[(ev.label == 0) & (p == 1)].sort_values("score", ascending=False)
    fn = ev[(ev.label == 1) & (p == 0)].sort_values("score")
    n_fp, n_fn = len(fp), len(fn)
    out = {
        "by_length": res["by_length"],
        "by_lang": res["by_lang"],
        "false_positives": cut(fp[COLS].head(8)),
        "false_negatives": cut(fn[COLS].head(8)),
    }
    json.dump(out, open("results/errors.json", "w"), indent=1, ensure_ascii=False, default=lambda v: v.item())

    fp, fn = fp.head(8), fn.head(8)

    for k in ["by_length", "by_lang"]:
        print(k, {n: (v["n"], round(v["pr_auc"], 3)) for n, v in res[k].items()}, flush=True)
    print("fp", n_fp, "fn", n_fn, "llm", int(ev.label.sum()), flush=True)
    for name, d in [("FP", fp), ("FN", fn)]:
        for _, r in d.iterrows():
            print(f"\n{name} score={r.score:.1f} len={r.length} lang={r.lang} gen={r.generator}\n{r.text[:260]!r}", flush=True)
