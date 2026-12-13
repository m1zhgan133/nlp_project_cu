import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    df = pd.read_parquet(a.input)[["id", "text"]]
    df.to_json(a.output, orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    main()
