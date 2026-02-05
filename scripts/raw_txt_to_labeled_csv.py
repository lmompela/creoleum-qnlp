import csv
import re
import argparse
from nltk.tokenize import word_tokenize
import nltk

nltk.download("punkt", quiet=True)

def tokenize_file(file_path):
    tokens = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Tokenize words
            tokens.extend(word_tokenize(line))
    return tokens

def write_csv(tokens_with_labels, output_csv_path):
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['token', 'label'])
        for token, label in tokens_with_labels:
            writer.writerow([token, label])

def main(creole_txt_path, not_creole_txt_path, output_csv_path):
    creole_tokens = tokenize_file(creole_txt_path)
    not_creole_tokens = tokenize_file(not_creole_txt_path)

    tokens_with_labels = [(tok, 'Creole') for tok in creole_tokens] + \
                         [(tok, 'Not_Creole') for tok in not_creole_tokens]

    write_csv(tokens_with_labels, output_csv_path)
    print(f"✅ CSV created with {len(tokens_with_labels)} tokens → {output_csv_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--creole', required=True, help="Path to Creole txt file")
    parser.add_argument('--not_creole', required=True, help="Path to Not-Creole (French or Other) txt file")
    parser.add_argument('--output_csv', required=True, help="Path to output CSV file")
    args = parser.parse_args()

    main(args.creole, args.not_creole, args.output_csv)
