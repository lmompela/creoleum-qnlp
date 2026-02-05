#!/usr/bin/env python3
# experiments/run_experiment_classical.py

import yaml
import string
import argparse
import pickle
import pandas as pd
import numpy as np
import nltk
import random

np.random.seed(42)
random.seed(42)

from sklearn.pipeline import make_pipeline
from nltk.tokenize import word_tokenize
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from utils.io import load_config
import regex as re
from features.feature_factory import get_feature_vector
from embeddings.embedding_factory import get_embedding

# ensure punkt is available
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def tokenize_file(path):
    with open(path, "r", encoding="utf-8") as f:
        print("Tokenizing Data...")
        return word_tokenize(f.read())


def prepare_balanced_training(creole_path, not_creole_path):
    print("Balancing training dataset...")
    c_tokens = tokenize_file(creole_path)
    n_tokens = tokenize_file(not_creole_path)
    m = min(len(c_tokens), len(n_tokens))
    c_res = resample(c_tokens,  n_samples=m, random_state=42)
    n_res = resample(n_tokens,  n_samples=m, random_state=42)

    data = (
        [(t, "Creole")     for t in c_res] +
        [(t, "Not_Creole") for t in n_res]
    )
    print("Done balancing!")
    return pd.DataFrame(data, columns=["token", "label"])


def run_training(cfg):
    pipeline  = cfg.get("pipeline", "quantum").lower()
    feats     = cfg["features"]["include"]
    entangled = cfg.get("embedding", {}).get("entangled", False)

    print(f"Pipeline: {pipeline.upper()}  |  Entangled: {entangled}")

    # 1) Build embedding function
    if pipeline == "quantum":
        emb = get_embedding(len(feats), entangled)
        mode = "entangled" if entangled else "product-state"
        print(f"→ Using quantum ({mode}) embedding")
    else:
        emb = lambda fv: fv[:len(feats)]
        print("→ Using purely classical pipeline (no quantum embeddings)")

    # 2) Instantiate decoder
    print("Instantiating the model...")
    mdl = cfg["model"].lower()
    if mdl == "logistic":
        params = cfg.get("logistic_params", {})
        base = LogisticRegression(
            max_iter=params.get("max_iter", 200),
            C=params.get("C", 1.0),
            penalty=params.get("penalty", "l2"),
            solver=params.get("solver", "lbfgs"),
        )
    elif mdl in ("svm", "svc"):
        params = cfg.get("svm_params", {})
        base = SVC(
            kernel=params.get("kernel", "rbf"),
            probability=params.get("probability", True),
            max_iter=params.get("max_iter", -1),
        )
    else:
        raise ValueError(f"Unknown model '{cfg['model']}'")

    clf = make_pipeline(StandardScaler(), base)

    # 3) Load & balance training data
    df_train = prepare_balanced_training(
        cfg["paths"]["train_creole"],
        cfg["paths"]["train_not_creole"],
    )

    # 4) Featurize + embed
    X, y = [], []
    print("Featurizing training data...")
    for _, row in df_train.iterrows():
        fv  = get_feature_vector(row["token"], feats)
        vec = emb(fv)                         # ← always call `emb`
        X.append(vec)
        y.append(row["label"])

    # 5) Train & save
    print("Training the model...")
    clf.fit(X, y)
    with open(cfg["paths"]["model_out"], "wb") as f:
        pickle.dump(clf, f)
    print(f"✅ Trained & saved {cfg['model']} to {cfg['paths']['model_out']}")

    return clf, emb, feats, pipeline


def run_eval(clf, emb, feats, pipeline, cfg):
    print("Running evaluation...")
    df_gold = (
        pd.read_csv(cfg["paths"]["eval_gold"])
          .dropna(subset=["token", "label"])
          .assign(
              token=lambda df: df.token.str.strip(),
              label=lambda df: df.label.str.strip()
          )
    )

    toks, preds = [], []
    for _, row in df_gold.iterrows():
        tok, true = row["token"], row["label"]
        # punctuation → echo ground truth
        if re.fullmatch(r"\p{P}+", tok):
            pred = true
        else:
            fv  = get_feature_vector(tok, feats)
            vec = emb(fv)
            pred = clf.predict([vec])[0]
        toks.append(tok)
        preds.append(pred)

    df_pred = pd.DataFrame({"token": toks, "predicted_label": preds})
    df_pred.to_csv(cfg["paths"]["pred_out"], index=False)
    print(f"✅ Predictions written to {cfg['paths']['pred_out']}")

    # sanity check
    if list(df_pred.token) != list(df_gold.token):
        print("❌ Token/length mismatch — aborting metrics")
        return

    report = classification_report(df_gold.label, df_pred.predicted_label)
    cm     = confusion_matrix(df_gold.label, df_pred.predicted_label)

    print("\n✅ Evaluation Report:\n")
    print(report)
    print("Confusion Matrix:")
    print(cm)

    # dump metrics
    if cfg["paths"].get("metrics_out"):
        with open(cfg["paths"]["metrics_out"], "w") as mf:
            mf.write("=== CONFIG ===\n")
            mf.write(yaml.safe_dump(cfg) + "\n")
            mf.write("=== REPORT ===\n")
            mf.write(report + "\n")
            mf.write("=== CM ===\n")
            mf.write(np.array2string(cm) + "\n")
        print(f"✅ Metrics written to {cfg['paths']['metrics_out']}")


def main():
    parser = argparse.ArgumentParser(description="Run Creole token-ID experiment")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print("=== CONFIG ===")
    print(yaml.safe_dump(cfg, sort_keys=False))

    clf, quantum_emb, feats, pipeline = run_training(cfg)
    run_eval(clf, quantum_emb, feats, pipeline, cfg)


if __name__ == "__main__":
    main()
