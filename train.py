import argparse
import json
import pickle
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, "exp")

from common import load

MAX_CHARS = 10000
C = 300


# порог подбираем на текстах, которые модель не видела: каждый генератор откладываем по очереди
def threshold(X, df):
    gen, lab = df.generator.values, df.label.values
    hum = np.where(gen == "human")[0]
    np.random.default_rng(0).shuffle(hum)
    scores, truth = [], []
    for g in gen:
        if g == "human":
            continue

        tr = np.where((gen != "human") & (gen != g))[0]
        tr = np.concatenate([tr, hum[::2]])
        te = np.concatenate([np.where(gen == g)[0], hum[1::2]])
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X[tr], lab[tr])
        scores.append(m.decision_function(X[te]))
        truth.append(lab[te])
    s, y = np.concatenate(scores), np.concatenate(truth)
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(qs[int(np.argmax([f1_score(y, s >= t) for t in qs]))])


def train(public_path, model_path):
    df = load(public_path)
    lab = df.label.values
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000, sublinear_tf=True, min_df=3)
    X = vec.fit_transform(df.text.str[:MAX_CHARS].fillna("").values)

    thr = threshold(X, df)
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, lab)
    pickle.dump({"vec": vec, "clf": clf, "threshold": thr}, open(model_path, "wb"))
    print(json.dumps({"threshold": thr}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--public", default="public.parquet")
    t.add_argument("--model", default="model/tfidf_lr.pkl")
    a = ap.parse_args()
    train(a.public, a.model)


if __name__ == "__main__":
    main()
