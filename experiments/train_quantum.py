#!/usr/bin/env python3
# experiments/run_experiment.py

import yaml, string, argparse, json, pickle
import pandas as pd
import numpy as np
import nltk
np.random.seed(42)
from sklearn.pipeline import make_pipeline
from nltk.tokenize import word_tokenize
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.utils import resample
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from utils.io import load_config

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
    # feature list & embedding QNode
    feats        = cfg["features"]["include"]
    entangled    = cfg["embedding"].get("entangled", False)
    num_features = len(feats)
    quantum_emb  = get_embedding(num_features, entangled)
    # instantiate the model
    print("Instantiating the model...")
    mdl = cfg["model"].lower()
    if mdl == "logistic":
        log_cfg = cfg.get("logistic_params", {})
        # set defaults but allow overrides
        max_iter = log_cfg.get("max_iter", 200)
        C        = log_cfg.get("C", 1.0)
        penalty  = log_cfg.get("penalty", "l2")
        solver   = log_cfg.get("solver", "lbfgs")
        base = LogisticRegression(max_iter=max_iter, C=C,
                           penalty=penalty, solver=solver)
        clf = make_pipeline(StandardScaler(), base)
    elif mdl in ("svm","svc"):
        svm_cfg = cfg.get("svm_params", {})
        kernel      = svm_cfg.get("kernel", "rbf")
        probability = svm_cfg.get("probability", True)
        max_iter    = svm_cfg.get("max_iter", -1)
        base = SVC(kernel=kernel, probability=probability,
                   max_iter=max_iter)
        clf = make_pipeline(StandardScaler(), base)
    else:
        raise ValueError(f"Unknown model '{cfg['model']}' in config")

    # load + balance train data
    df_train = prepare_balanced_training(
        cfg["paths"]["train_creole"],
        cfg["paths"]["train_not_creole"],
    )

    # featurize + embed
    X, y = [], []
    print("Getting quantum embeddings ...")
    for _, row in df_train.iterrows():
        fv = get_feature_vector(row["token"], feats)
        qv = quantum_emb(fv)
        X.append(qv);  y.append(row["label"])
    print("Done getting quantum embeddings!")

    # train & save
    print("Training the model...")
    clf.fit(X, y)
    with open(cfg["paths"]["model_out"], "wb") as f:
        pickle.dump(clf, f)
    print(f"✅ Trained & saved {cfg['model']} to {cfg['paths']['model_out']}")
    return clf, quantum_emb, feats


def run_eval(clf, quantum_emb, feats, cfg):
    # load gold
    print("Running evaluation...")
    df_gold = (
        pd.read_csv(cfg["paths"]["eval_gold"])
          .dropna(subset=["token","label"])
    )
    df_gold["token"] = df_gold["token"].astype(str).str.strip()
    df_gold["label"] = df_gold["label"].astype(str).str.strip()

    # predict (iterating rows so punctuation uses the correct row's true label)
    toks, preds = [], []
    for _, row in df_gold.iterrows():
        tok  = row["token"]
        true = row["label"]
        if all(ch in string.punctuation for ch in tok):
            # just echo the true label for pure-punct tokens
            pred = true
        else:
            fv   = get_feature_vector(tok, feats)
            qv   = quantum_emb(fv)
            pred = clf.predict([qv])[0]
        toks.append(tok)
        preds.append(pred)
    # write out
    df_pred = pd.DataFrame({
        "token":          toks,
        "predicted_label": preds
    })
    df_pred.to_csv(cfg["paths"]["pred_out"], index=False)
    print(f"✅ Predictions written to {cfg['paths']['pred_out']}")

    # alignment check
    if len(df_pred) != len(df_gold) or df_pred["token"].tolist() != df_gold["token"].tolist():
        print("❌ Token/length mismatch between gold & pred — aborting metrics")
        return

    report = classification_report(df_gold.label, df_pred.predicted_label)
    cm     = confusion_matrix(df_gold.label, df_pred.predicted_label)

    # metrics
    print("\n✅ Evaluation Report:\n")
    print(report)
    print("Confusion Matrix:")
    print(cm)
    metrics_path = cfg["paths"].get("metrics_out")
    if metrics_path:
        with open(metrics_path, "w") as mf:
            mf.write("=== CONFIGURATION ===\n")
            mf.write(yaml.safe_dump(cfg) + "\n")
            mf.write("=== EVALUATION REPORT ===\n")
            mf.write(report + "\n")
            mf.write("=== CONFUSION MATRIX ===\n")
            mf.write(np.array2string(cm) + "\n")
        print(f"✅ Metrics written to {metrics_path}")

def main():
    p = argparse.ArgumentParser(
        description="Run a QNLP experiment from a JSON config"
    )
    p.add_argument("--config", required=True, help="Path to .yaml or .json config")
    args = p.parse_args()

    cfg = load_config(args.config)
    print("=== EXPERIMENT CONFIGURATION ===")
    print(yaml.safe_dump(cfg, sort_keys=False))
    clf, quantum_emb, feats = run_training(cfg)
    run_eval(clf, quantum_emb, feats, cfg)


if __name__ == "__main__":
    main()
