import nltk
from nltk.tokenize import word_tokenize

# ensure punkt models are downloaded on first import
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

def simple_tokenize(text: str) -> list[str]:
    """
    Basic word tokenizer wrapping NLTK's word_tokenize. 
    Called by all training and evaluation scripts to turn raw text files into token lists.
    """
    return word_tokenize(text)


def load_and_tokenize(path: str) -> list[str]:
    """
    Read a text file from disk, drop empty lines, and tokenize the content.
    Used in prepare_balanced_training and other data-loading routines.
    """
    with open(path, 'r', encoding='utf-8') as f:
        data = f.read()
    return simple_tokenize(data)
