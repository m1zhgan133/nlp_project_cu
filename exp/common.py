import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def load(path="public.parquet"):
    df = pd.read_parquet(path)
    return df.reset_index(drop=True)


def tpr1(y, s):
    f, t, _ = roc_curve(y, s)
    return float(t[f <= 0.01].max())


def core(y, s):
    return {"pr_auc": float(average_precision_score(y, s)),
            "roc_auc": float(roc_auc_score(y, s)),
            "tpr_at_fpr_1pct": tpr1(y, s)}


def gens(df):
    return [g for g in df.generator.unique() if g != "human"]


# human делится пополам: одна половина идёт в обучение, вторая всегда в проверку
def split(df, g):
    gen = df.generator.values
    hum = np.where(gen == "human")[0]
    np.random.default_rng(0).shuffle(hum)

    tr = np.where((gen != "human") & (gen != g))[0]
    tr = np.concatenate([tr, hum[::2]])
    te = np.concatenate([np.where(gen == g)[0], hum[1::2]])
    return list(tr), list(te)


# leave-one-generator-out: генератор g не попадает в обучение
def logo(df, fit_score, gs=None):
    gen, lab = df.generator.values, df.label.values
    res = {}
    for g in gs or gens(df):
        tr, te = split(df, g)
        n = int((gen[te] == g).sum())
        res[g] = {"n_llm": n, **core(lab[te], fit_score(tr, te))}
    return res


# скоры и метки из всех фолдов logo вместе, по ним выбираем порог
def oof(df, fit_score):
    lab = df.label.values
    s, y = [], []
    for g in gens(df):
        tr, te = split(df, g)
        s.append(fit_score(tr, te))
        y.append(lab[te])
    return np.concatenate(s), np.concatenate(y)


def thr(s, y):
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    best, f1 = qs[0], 0.0
    for q in qs:
        v = f1_score(y, s >= q)
        if v > f1:
            best, f1 = q, v
    return float(best)


def mean(res):
    out = {}
    for k in ["pr_auc", "roc_auc", "tpr_at_fpr_1pct"]:
        out[k] = round(float(np.mean([v[k] for v in res.values()])), 3)
    return out


def lr(X, lab, c):
    def fit_score(tr, te):
        m = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(X[tr], lab[tr])
        return m.decision_function(X[te])

    return fit_score
