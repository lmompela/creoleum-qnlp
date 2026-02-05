# QNLP for GitHub

A Quantum Natural Language Processing (QNLP) framework for language classification and analysis using quantum-inspired feature embeddings.

## Overview

This project combines classical NLP features with quantum computing techniques to perform language classification tasks. It uses quantum embeddings to encode linguistic features such as entropy, vowel ratio, and syllable complexity into quantum states for enhanced classification.

## Features

- **Quantum Feature Embeddings**: Leverages PennyLane to create quantum embeddings of text features
- **Classical and Quantum Hybrid Models**: Supports both traditional ML and quantum-enhanced classification
- **Multi-dimensional Analysis**: Includes 1D, 2D, and 3D quantum embedding experiments
- **Linguistic Feature Engineering**: Custom feature extractors for entropy, syllable complexity, and more
- **Language Classification**: Tools for training and evaluating language classifiers

## Project Structure

```
.
├── run.py                # Main training script (all pipelines)
├── predict.py            # Prediction script (all pipelines)
├── evaluate.py           # Evaluation script (all pipelines)
├── config.yaml           # Default configuration
├── config.sample.yaml    # Sample data configuration
├── requirements.txt      # Python dependencies
├── setup.py              # Package installation
├── data/
│   └── sample/          # Sample datasets for testing
├── embeddings/          # Quantum embedding implementations
├── features/            # Feature extraction and engineering
├── experiments/         # Backend training implementations
│   ├── train_quantum.py
│   ├── train_classical.py
│   ├── train_traditional.py
│   └── compare_errors.py
├── scripts/             # Standalone utility scripts
│   ├── language_classifier.py  # N-gram classifier
│   ├── evaluate_classifier.py  # Simple evaluation
│   ├── extract_sentences.py    # Data extraction
│   ├── converter.py            # Format conversion
│   └── raw_txt_to_labeled_csv.py
├── models/              # Saved trained models
└── utils/               # Helper utilities
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd qnlp_for_github_clean
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. **Quick test with sample data:**
```bash
# Run a fast experiment with included sample data (~10-30 seconds)
python run.py --config config.sample.yaml
```

This verifies your installation works before using your own datasets!

## Usage

### Complete Pipeline (All Three Methods)

The project supports **three pipelines** through a unified interface:

**1. Train a model:**
```bash
# Quantum pipeline (default)
python run.py --config config.sample.yaml

# Classical pipeline (no quantum embeddings)
python run.py --pipeline classical --config config.sample.yaml

# Traditional baseline
python experiments/train_traditional.py
```

**2. Predict on new data:**
```bash
python predict.py \
    --model models/model_sample.pkl \
    --config config.sample.yaml \
    --input data/new_tokens.csv \
    --output results/new_predictions.csv
```

**3. Evaluate predictions:**
```bash
python evaluate.py --config config.yaml
```

All three commands work for **quantum, classical, AND traditional** pipelines!

### Quick Start with Sample Data

Test the installation:
```bash
# Train (30 seconds)
python run.py --config config.sample.yaml

# Predict
python predict.py \
    --model models/model_sample.pkl \
    --config config.sample.yaml \
    --input data/sample/test_sample.csv \
    --output results/test_predictions.csv

# Evaluate
python evaluate.py --config config.sample.yaml
```

### Using Your Own Data

**Train:**
```bash
# Place your training data in data/ directory
python run.py
```

**Predict on new data:**
```bash
python predict.py \
    --model models/model.pkl \
    --config config.yaml \
    --input data/my_new_data.csv \
    --output results/my_predictions.csv
```

Your input CSV should have at least a `token` column:
```csv
token
bonjou
mwen
pale
```

### Customizing Experiments

All pipelines use the same clean interface:

```bash
# Quantum with entanglement
python run.py --features entropy vowel_ratio --entangled

# Classical baseline
python run.py --pipeline classical --model svm

# Traditional (separate script)
python experiments/train_traditional.py
```

See [CONFIG_GUIDE.md](CONFIG_GUIDE.md) for all configuration options.

## Dependencies

- Python 3.8+
- PennyLane (quantum computing framework)
- scikit-learn (classical ML)
- pandas (data manipulation)
- NumPy (numerical computing)
- NLTK (natural language processing)
- PyYAML (configuration files)

## Research Context

This project explores the intersection of quantum computing and natural language processing, investigating whether quantum-inspired embeddings can improve language classification tasks. The approach uses quantum circuits to encode linguistic features into quantum states, which are then measured to produce feature vectors for classical machine learning models.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

See LICENSE file for details.

## Citation

If you use this code in your research, please cite accordingly.

## Contact

For questions or collaboration inquiries, please open an issue on GitHub.
