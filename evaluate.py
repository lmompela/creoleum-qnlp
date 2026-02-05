#!/usr/bin/env python3
"""
Evaluation Script (Works for ALL Pipelines)

Evaluate model predictions against gold standard labels.
Works with quantum, classical, and traditional pipelines.

Usage:
    python evaluate.py --config config.yaml
"""

import argparse, pickle, re, string
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
import random
np.random.seed(42)
random.seed(42)
import regex as reg
from utils.io import load_config
from features.feature_factory import get_feature_vector
from embeddings.embedding_factory import get_embedding

def load_and_align(gold_path, pred_path):
    dg = (
        pd.read_csv(gold_path)
          .dropna(subset=["token","label"])
          .assign(
              token    = lambda df: df.token.str.strip(),
              label    = lambda df: df.label.str.strip(),
              position = lambda df: range(len(df))
          )
    )
    dp = (
        pd.read_csv(pred_path)
          .dropna(subset=["token","predicted_label"])
          .assign(
              token           = lambda df: df.token.str.strip(),
              predicted_label = lambda df: df.predicted_label.str.strip(),
              position        = lambda df: range(len(df))
          )
    )
    df = pd.merge(dg, dp, on=["token","position"], how="inner")
    df = df[~df['token'].apply(lambda t: bool(reg.fullmatch(r"\p{P}+", t)))]
    return df

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to YAML config")
    args = p.parse_args()

    cfg      = load_config(args.config)
    pipeline = cfg.get("pipeline","quantum").lower()
    feats    = cfg["features"]["include"]
    entangled= cfg.get("embedding",{}).get("entangled", False)

    print(f"[DEBUG] pipeline={pipeline}, entangled={entangled}")

    # pick up embedding factory
    if pipeline == "quantum":
        emb = get_embedding(len(feats), entangled)
    else:
        emb = lambda fv: fv[:len(feats)]  # identity

    # load model
    clf: Pipeline = pickle.load(open(cfg["paths"]["model_out"], "rb"))

    # align gold & preds
    df = load_and_align(cfg["paths"]["eval_gold"],
                        cfg["paths"]["pred_out"])

    rows = []
    for _, row in df.iterrows():
        tok, true, pred = row["token"], row["label"], row["predicted_label"]
        fv  = get_feature_vector(tok, feats)
        vec = emb(fv)
        assert len(vec) == len(feats), f"expected {len(feats)} dims, got {len(vec)}"

        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba([vec])[0]
            conf  = float(np.max(proba))
        else:
            dfun = clf.decision_function([vec])[0]
            conf = float(abs(dfun)) if np.ndim(dfun)==0 else float(max(abs(dfun)))

        rows.append({
            "token":           tok,
            "true_label":      true,
            "predicted_label": pred,
            "confidence":      conf,
            **{ feats[i]: float(fv[i]) for i in range(len(feats)) }
        })

    out = pd.DataFrame(rows)
    out.to_csv(cfg["paths"]["analysis_out"], index=False)
    total = len(out)
    errors= (out.true_label != out.predicted_label).sum()
    print(f"✅ Error analysis saved to {cfg['paths']['analysis_out']}")
    print(f"📊 Total errors: {errors} / {total}")
    print("\n🔍 Sample misclassifications:\n",
          out[out.true_label != out.predicted_label].head(10))

if __name__=="__main__":
    main()
