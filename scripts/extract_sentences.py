#!/usr/bin/env python3
import argparse

def extract_sentences(conllu_path, output_txt_path):
    """
    Reads a CoNLL-U file, extracts each '# text = ...' line,
    and writes the sentence text (after the '= ') one per line
    into a plain text file.
    """
    with open(conllu_path, 'r', encoding='utf-8') as fin, \
         open(output_txt_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            if line.startswith('# text ='):
                # split once at the first '=' and strip whitespace
                _, sent = line.split('=', 1)
                fout.write(sent.strip() + '\n')

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description="Extract sentences from a CoNLL-U file's '# text = ' comments"
    )
    p.add_argument('input_conllu',
                   help="Path to your .conllu file")
    p.add_argument('output_txt',
                   help="Path to write the extracted sentences (.txt)")
    args = p.parse_args()

    extract_sentences(args.input_conllu, args.output_txt)
    print(f"✅ Extracted sentences written to {args.output_txt}")
