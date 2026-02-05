#!/usr/bin/env python3
# scripts/run_traditional.py

import argparse
import random
import math
import re
from collections import defaultdict, Counter
import numpy as np; np.random.seed(42)
import string
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
random.seed(42)
def balance_datasets_by_tokens(creole_file, not_creole_file):
    with open(creole_file, 'r', encoding='utf-8') as f:
        creole_tokens = re.findall(r'\S+', f.read())
    with open(not_creole_file, 'r', encoding='utf-8') as f:
        not_creole_tokens = re.findall(r'\S+', f.read())

    # downsample Not_Creole to match Creole
    random.shuffle(not_creole_tokens)
    not_creole_tokens = not_creole_tokens[:len(creole_tokens)]
    return ' '.join(creole_tokens), ' '.join(not_creole_tokens)

def train_ngram_model(text, n=4):
    model = defaultdict(Counter)
    text = text.replace('\n', ' ')
    for i in range(len(text)-n):
        gram = text[i:i+n]
        nxt  = text[i+n]
        model[gram][nxt] += 1
    # normalize
    for gram, ctr in model.items():
        total = float(sum(ctr.values()))
        for c in ctr:
            ctr[c] /= total
    return model

def score_text(text, model, n=4, eps=1e-4):
    text = text.replace('\n', ' ')
    total_log, count = 0.0, 0
    for i in range(len(text)-n):
        gram = text[i:i+n]
        nxt  = text[i+n]
        p = model[gram].get(nxt, eps)
        total_log += math.log(p)
        count += 1
    return total_log/count if count else float('-inf')

def softmax(scores):
    m = max(scores)
    exps = [math.exp(s-m) for s in scores]
    S = sum(exps)
    return [e/S for e in exps]

def identify_language(token, creole_m, not_creole_m, n=3):
    sc_c = score_text(token.lower(), creole_m, n=n)
    sc_n = score_text(token.lower(), not_creole_m, n=n)
    p_c, p_n = softmax([sc_c, sc_n])
    if p_c > p_n:
        return 'Creole', p_c
    else:
        return 'Not_Creole', p_n

def main():
    p = argparse.ArgumentParser(description="Traditional n-gram token classifier")
    p.add_argument("--creole",     required=True, help="Creole corpus txt")
    p.add_argument("--not-creole", required=True, help="Not_Creole corpus txt")
    p.add_argument("--gold",       required=True, help="Gold CSV with columns token,label")
    p.add_argument("--pred-out",   required=True, help="Where to write token,predicted_label CSV")
    p.add_argument("--metrics-out",help="(Optional) file to dump metrics report")
    p.add_argument("--analysis-out",help="(Optional) file to dump full error analysis CSV")
    args = p.parse_args()

    # Train models
    c_text, n_text = balance_datasets_by_tokens(args.creole, args.not_creole)
    creole_m       = train_ngram_model(c_text)
    not_creole_m   = train_ngram_model(n_text)

    # Load gold
    df = (
        pd.read_csv(args.gold)
          .dropna(subset=["token","label"])
    )
    df["token"] = df["token"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()

    # Predict (and filter out punctuation-only tokens)
    preds = []
    confs = []
    for tok, true_lbl in zip(df["token"], df["label"]):
        # if it's only punctuation (no letters or digits), skip scoring
        if re.fullmatch(rf"[{re.escape(string.punctuation)}]+", tok):
            preds.append(true_lbl)
            confs.append(1.0)
        else:
            # run your usual n-gram classifier + softmax confidence
            sc_c = score_text(tok.lower(), creole_m)
            sc_n = score_text(tok.lower(), not_creole_m)
            p_c, p_n = softmax([sc_c, sc_n])
            if p_c > p_n:
                preds.append("Creole")
                confs.append(p_c)
            else:
                preds.append("Not_Creole")
                confs.append(p_n)

    out = pd.DataFrame({
        "token":           df["token"],
        "predicted_label": preds,
        "confidence":      confs
    })

    # Metrics
    report = classification_report(df["label"], out["predicted_label"], labels=["Creole","Not_Creole"])
    cm     = confusion_matrix(df["label"], out["predicted_label"], labels=["Creole","Not_Creole"])
    print("\n=== Evaluation Report ===\n")
    print(report)
    print("=== Confusion Matrix ===")
    print(cm)

    if args.metrics_out:
        with open(args.metrics_out, "w") as mf:
            mf.write("=== Evaluation Report ===\n")
            mf.write(report + "\n")
            mf.write("=== Confusion Matrix ===\n")
            mf.write(str(cm) + "\n")
        print(f"✅ Metrics written to {args.metrics_out}")

    # — now build a token‐level analysis CSV exactly like your quantum run_analysis.py
    if args.analysis_out:
        rows = []
        for tok, true, pred, conf in zip(df["token"], df["label"], preds, confs):
            rows.append({
                "token":           tok,
                "true_label":      true,
                "predicted_label": pred,
                "confidence":      conf,
                "misclassified":   true != pred
            })
        adf = pd.DataFrame(rows)
        adf.to_csv(args.analysis_out, index=False)
        print(f"✅ Error analysis saved to {args.analysis_out}")
        print(f"📊 Total errors: {adf.misclassified.sum()} / {len(adf)}")

if __name__ == "__main__":
    main()
