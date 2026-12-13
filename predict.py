import argparse
import os
import pickle

import numpy as np
import pandas as pd

MAX_CHARS = 10000


def predict(model_path, inp, out):
    m = pickle.load(open(model_path, "rb"))
    df = pd.read_json(inp, lines=True, dtype={"id": str})
    df = df.drop_duplicates("id")
    if "text" in df:
        df["text"] = df.text.where(df.text.notna(), "").astype(str).str[:MAX_CHARS]
    else:
        df["text"] = ""

    s = m["clf"].decision_function(m["vec"].transform(df.text.values))
    s = np.nan_to_num(np.asarray(s, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
    pred = pd.DataFrame({"id": df.id, "score": s, "pred": (s >= m["threshold"]).astype(int)})

    pred.to_csv(out, index=False)


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--model", default=os.path.join(root, "model", "tfidf_lr.pkl"))
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    predict(a.model, a.input, a.output)


if __name__ == "__main__":
    main()
