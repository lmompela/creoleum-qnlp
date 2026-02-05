#!/usr/bin/env python3
"""
compare_errors.py

Given two error‐analysis CSVs (with columns token, true_label,
predicted_label, etc.), this script computes:

  - total misclassification counts for each model;
  - tokens misclassified by BOTH models, with counts;
  - tokens misclassified only by model A, and only by model B.
"""

import pandas as pd
import argparse

def load_errors(path):
    df = pd.read_csv(path)
    # ensure we only look at real errors
    df['mis'] = df['true_label'] != df['predicted_label']
    return df[df['mis']]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--not_ent', required=True,
                   help='Error‐analysis CSV for 3D quantum without entanglement')
    p.add_argument('--ent',    required=True,
                   help='Error‐analysis CSV for 3D quantum with entanglement')
    args = p.parse_args()

    df_not = load_errors(args.not_ent)
    df_ent = load_errors(args.ent)

    # total errors
    total_not = len(df_not)
    total_ent = len(df_ent)
    print(f"Total errors (not entangled): {total_not} / {len(df_not)+len(df_not.index.drop(df_not.index))}")
    print(f"Total errors (entangled):     {total_ent} / {len(df_ent)+len(df_ent.index.drop(df_ent.index))}\n")

    # count misclassifications per token
    not_counts = df_not['token'].value_counts()
    ent_counts = df_ent['token'].value_counts()

    # tokens both got wrong
    common = pd.DataFrame({
        'not_entangled': not_counts,
        'entangled':     ent_counts
    }).fillna(0).loc[ not_counts.index.intersection(ent_counts.index) ]
    print("Tokens misclassified BY BOTH models (token: not_entangled_count, entangled_count):")
    for token, row in common.sort_values(by=['not_entangled','entangled'], ascending=False).head(50).iterrows():
        print(f"  {token!r}: {int(row['not_entangled'])}, {int(row['entangled'])}")
    print()

    # tokens unique to each
    unique_not = not_counts[ ~not_counts.index.isin(ent_counts.index) ]
    unique_ent = ent_counts[ ~ent_counts.index.isin(not_counts.index) ]

    print("Tokens misclassified ONLY by not_entangled model (top 50):")
    for token, cnt in unique_not.head(50).items():
        print(f"  {token!r}: {cnt}")
    print()

    print("Tokens misclassified ONLY by entangled model (top 50):")
    for token, cnt in unique_ent.head(50).items():
        print(f"  {token!r}: {cnt}")
    print()

if __name__=='__main__':
    main()
