import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


def char(df, ng=(2, 4), mf=300000, cut=10000):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=ng, max_features=mf, sublinear_tf=True, min_df=3)
    return v.fit_transform(df.text.str[:cut].values)


MARKS = [
    r"^#{1,6} ", r"^\s*[-*+] ", r"^\s*\d+\. ", r"\*\*", r"`", r"\[.*?\]\(.*?\)", r"^>",
    r"\n\n", "—", "–", r"\|", r"\]", "»", "«", '"', "!", ";", ":",
]

# разметка, пунктуация и длина предложений
def hand(df):
    rows = []
    for t in df.text.str[:50000].values:
        lines = t.split("\n")
        sent = [len(s) for s in re.split(r"[.!?]+", t) if s.strip()]

        f = [len(re.findall(p, t, flags=re.M)) / (len(lines) or 1) for p in MARKS]
        f += [
            np.mean(sent) / 100, np.std(sent) / 100, np.mean(sent) / (np.std(sent) + 1),
            sum(l.isspace() for l in lines) / (len(lines) or 1),
            len(t) / 1000, np.log1p(len(t)) / 10, t.count("\n") / (len(t) + 1) * 100,
        ]
        rows.append(f)
    return StandardScaler().fit_transform(np.nan_to_num(np.array(rows, dtype=np.float32)))
