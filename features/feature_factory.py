# features/feature_factory.py
import numpy as np
import re
from collections import Counter
import unicodedata

def remove_diacritics(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text)
                   if unicodedata.category(c) != 'Mn')

def compute_entropy(token):
    token = token.lower()
    if not token:
        return 0.0
    counts = Counter(token)
    probs = [freq / len(token) for freq in counts.values()]
    return -sum(p * np.log2(p) for p in probs)

def compute_vowel_ratio(token):
    token = remove_diacritics(token.lower())
    vowels = set("aeiouy")
    count = sum(1 for char in token if char in vowels)
    return count / max(1, len(token))

def estimate_syllable_complexity(token):
    """
    Compute the relative frequencies of syllable patterns:
    V   : single vowel occurrences
    CV  : consonant-vowel sequences
    CCV : consonant-consonant-vowel sequences
    Returns a probability distribution over [V, CV, CCV].
    """
    token = token.lower()
    # strip non-letters
    chars = re.sub(r'[^a-zàâäéèêëîïôöùûüœ]+', '', token)
    total = len(chars)
    if total == 0:
        return np.array([0.0, 0.0, 0.0])
    # patterns
    V   = len(re.findall(r'(?<![bcdfghjklmnpqrstvwxyz])[aeiouyàâäéèêëîïôöùûüœ](?![bcdfghjklmnpqrstvwxyz])', chars))
    CV  = len(re.findall(r'[bcdfghjklmnpqrstvwxyz][aeiouyàâäéèêëîïôöùûüœ]', chars))
    CCV = len(re.findall(r'[bcdfghjklmnpqrstvwxyz]{2}[aeiouyàâäéèêëîïôöùûüœ]', chars))
    counts = np.array([V, CV, CCV], dtype=float)
    # normalize
    probs = counts / max(1, counts.sum())
    return probs

def get_feature_vector(token, features):
    if not isinstance(token, str):
        token = str(token) if token is not None else ""

    vec = []
    for feat in features:
        if feat == "entropy":
            val = compute_entropy(token) / np.log2(26)
            vals = np.array([val])
        elif feat == "vowel_ratio":
            val = compute_vowel_ratio(token)
            vals = np.array([val])
        elif feat == "syllable_complexity":
            vals = estimate_syllable_complexity(token)
        else:
            raise ValueError(f"Unknown feature: {feat}")
        # scale all values in this feature to [0, π]
        for v in vals:
            vec.append(min(v, 1.0) * np.pi)
    return np.array(vec)
