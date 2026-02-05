#!/usr/bin/env python3
import argparse
import sys
from sklearn.metrics import classification_report, precision_recall_fscore_support

def load_labels(path, label_col=2):
    """
    Read labels from `path`, skipping blank lines and lines starting with '#'.
    Each valid line is split on whitespace and the label is taken from column `label_col`.
    """
    labels = []
    with open(path, encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) <= label_col:
                sys.exit(f"Error: line {lineno} in {path!r} has fewer than {label_col+1} columns:\n  {line}")
            labels.append(parts[label_col])
    return labels

def main():
    p = argparse.ArgumentParser(
        description="Compute P/R/F1 comparing a gold file vs. a prediction file."
    )
    p.add_argument("gold", help="Gold file (idx token tag …), one token per line.")
    p.add_argument("pred", help="Pred file, same format & alignment.")
    p.add_argument("-c","--col", type=int, default=2,
                   help="0-based column index for the label (default=2).")
    p.add_argument("-o","--output", default="results.txt",
                   help="Where to write the report.")
    args = p.parse_args()

    y_true = load_labels(args.gold, args.col)
    y_pred = load_labels(args.pred, args.col)

    if len(y_true) != len(y_pred):
        sys.exit(f"Error: mismatch in #labels: gold={len(y_true)} pred={len(y_pred)}")

    # Per-class breakdown
    report = classification_report(y_true, y_pred, digits=4)

    # Macro/micro averages
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )

    with open(args.output, "w", encoding='utf-8') as out:
        out.write("=== Per‐class Precision / Recall / F1 ===\n")
        out.write(report + "\n")
        out.write("=== Averages ===\n")
        out.write(f"Macro-avg  P={p_macro:.4f} R={r_macro:.4f} F1={f1_macro:.4f}\n")
        out.write(f"Micro-avg  P={p_micro:.4f} R={r_micro:.4f} F1={f1_micro:.4f}\n")

    print(f"Done ➞ report written to {args.output}")

if __name__=="__main__":
    main()
