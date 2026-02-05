#!/usr/bin/env python3
import argparse
import random
import math
import re
import nltk
from collections import defaultdict, Counter
from nltk.tokenize import word_tokenize

# Ensure both punkt models are available
nltk.download('punkt',   quiet=True)
nltk.download('punkt_tab', quiet=True)

########################
# 1. DATA BALANCING & N-GRAM TRAINING
########################
def balance_datasets_by_tokens(creole_file, french_file):
    with open(creole_file, 'r', encoding='utf-8') as f:
        creole_text = f.read()
    with open(french_file, 'r', encoding='utf-8') as f:
        french_text = f.read()

    creole_tokens = re.findall(r'\S+', creole_text)
    french_tokens = re.findall(r'\S+', french_text)

    target = len(creole_tokens)
    random.shuffle(french_tokens)
    balanced_french = french_tokens[:target]

    return ' '.join(creole_tokens), ' '.join(balanced_french)

def train_ngram_model(text, n=3):
    model = defaultdict(Counter)
    text = text.replace('\n', ' ')
    for i in range(len(text) - n):
        gram = text[i:i+n]
        nxt  = text[i+n]
        model[gram][nxt] += 1
    for gram, cnt in model.items():
        total = float(sum(cnt.values()))
        for c in cnt:
            cnt[c] /= total
    return model

def score_text(text, model, n=3, eps=1e-6):
    text = text.replace('\n', ' ')
    total_log = 0.0
    count = 0
    for i in range(len(text) - n):
        gram = text[i:i+n]
        nxt  = text[i+n]
        p = model[gram].get(nxt, eps)
        total_log += math.log(p)
        count += 1
    return total_log/count if count>0 else float('-inf')

def softmax(scores):
    m = max(scores)
    exps = [math.exp(s-m) for s in scores]
    S = sum(exps)
    return [e/S for e in exps]

def identify_language(sent, creole_m, french_m, n=3):
    sc_c = score_text(sent.lower(), creole_m, n=n)
    sc_f = score_text(sent.lower(), french_m,  n=n)
    c_prob, f_prob = softmax([sc_c, sc_f])
    return {'Creole': c_prob, 'French': f_prob}

########################
# 2. SENTENCE SPLITTING (newline = boundary)
########################
def split_sentences(text):
    # Normalize Windows CRLF to LF
    text = text.replace('\r\n', '\n')
    # First split on any run of newlines:
    parts = re.split(r'\n+', text)
    sentences = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        # Then within each chunk, split on . ? ! + whitespace
        subs = re.split(r'(?<=[\.?!])\s+', part)
        for s in subs:
            s = s.strip()
            if s:
                sentences.append(s)
    return sentences

########################
# 3. TOKEN‐LEVEL CLASSIFICATION
########################
def classify_tokens(sentence, creole_m, french_m, window_size=3, n=3):
    tokens = word_tokenize(sentence)
    N = len(tokens)
    probs = [[] for _ in tokens]

    for start in range(N):
        end = min(N, start+window_size)
        if end-start < window_size:
            start = max(0, end-window_size)
        window = tokens[start:end]
        lang_p = identify_language(' '.join(window), creole_m, french_m, n=n)
        for idx in range(start, end):
            probs[idx].append(lang_p)

    output = []
    for tok, lst in zip(tokens, probs):
        avg_c = sum(d['Creole'] for d in lst) / len(lst)
        avg_f = sum(d['French'] for d in lst) / len(lst)
        if avg_c > avg_f:
            label, score = 'Creole', avg_c
        else:
            label, score = 'French', avg_f
        output.append((tok, label, score))
    return output

########################
# 4. MAIN & I/O
########################
def main():
    p = argparse.ArgumentParser(
        description="Annotate tokens as Creole vs French in CoNLL‐TSV"
    )
    p.add_argument('--creole_training', type=str, required=True,
                   help="path to creole_dataset.txt")
    p.add_argument('--french_training', type=str, required=True,
                   help="path to french_dataset.txt")
    p.add_argument('--input_txt', type=str, required=True,
                   help="path to raw text file to annotate")
    p.add_argument('--output_csv', type=str, required=True,
                   help="CSV output path")
    args = p.parse_args()

    # 1. Balance & Train
    cre_text, fr_text = balance_datasets_by_tokens(
        args.creole_training, args.french_training)
    cre_model = train_ngram_model(cre_text)
    fr_model  = train_ngram_model(fr_text)

    # 2. Read & Split into sentences
    with open(args.input_txt, 'r', encoding='utf-8') as f:
        doc = f.read()
    sentences = split_sentences(doc)

    # 3. Annotate
    with open(args.output_tsv, 'w', encoding='utf-8') as out:
        for sent in sentences:
            out.write(f"# text = {sent}\n")
            toks = classify_tokens(sent, cre_model, fr_model)
            for i, (tok, lbl, sc) in enumerate(toks, 1):
                out.write(f"{i}\t{tok}\t{lbl}\t{sc:.4f}\n")
            out.write("\n")

    print(f"✅ Annotations written to {args.output_csv}")

if __name__ == '__main__':
    main()
