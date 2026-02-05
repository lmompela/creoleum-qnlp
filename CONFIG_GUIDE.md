# Configuration Guide

## 🎯 Industry-Standard Configuration

Instead of maintaining 27+ separate config files, this project uses **a single base config with command-line overrides** - a common industry pattern used by tools like PyTorch, Hugging Face, and scikit-learn.

## 📁 Files

- **`config.yaml`** - Base configuration with sensible defaults
- **`run.py`** - Enhanced runner script with CLI argument parsing
- **`experiments/configs/archive/`** - Old individual configs (kept for reference)

## 🚀 Usage

### Default Configuration

Run with all defaults (3 features, no entanglement, logistic regression, quantum pipeline):

```bash
python run.py
```

### Override Features

Run with specific features:

```bash
# Single feature
python run.py --features entropy

# Two features
python run.py --features entropy vowel_ratio

# All three features (same as default)
python run.py --features entropy vowel_ratio syllable_complexity
```

### Enable Quantum Entanglement

```bash
python run.py --entangled

# Or disable explicitly
python run.py --no-entangled
```

### Change Model Type

```bash
# Use SVM instead of logistic regression
python run.py --model svm

# Combine with other options
python run.py --features entropy --model svm --entangled
```

### Classical vs Quantum Pipeline

```bash
# Run classical (non-quantum) pipeline
python run.py --pipeline classical

# Quantum pipeline (default)
python run.py --pipeline quantum
```

### Combine Multiple Options

```bash
# Complex example: 2D features, entangled, SVM
python run.py \
    --features entropy vowel_ratio \
    --entangled \
    --model svm

# Classical baseline with all features
python run.py \
    --pipeline classical \
    --features entropy vowel_ratio syllable_complexity \
    --model logistic
```

### Dry Run (Preview Configuration)

```bash
# See what configuration will be used without running
python run.py --features entropy --entangled --dry-run
```

### Custom Config File

```bash
# Use a different base config
python run.py --config my_custom_config.yaml --entangled
```

## 📋 Configuration File Format

The `config.yaml` structure:

```yaml
features:
  include:
    - entropy
    - vowel_ratio
    - syllable_complexity

embedding:
  entangled: false

pipeline: quantum  # or "classical"
model: logistic    # or "svm"

paths:
  train_creole: data/creole_dataset.txt
  train_not_creole: data/french_dataset.txt
  eval_gold: data/test_qnlp.csv
  pred_out: results/predictions.csv
  model_out: models/model.pkl
  metrics_out: results/metrics.txt
```

## 🎨 Comparison: Old vs New

### ❌ Old Way (Not Industry Standard)
```bash
# Had to maintain 27 separate config files:
python experiments/run_experiment.py --config experiments/configs/1D_entropy_logistic.yaml
python experiments/run_experiment.py --config experiments/configs/1D_entropy_svm.yaml
python experiments/run_experiment.py --config experiments/configs/2D_entropy_vowel_entangled.yaml
python experiments/run_experiment.py --config experiments/configs/2D_entropy_vowel_not_entangled.yaml
# ... and 23 more files!
```

### ✅ New Way (Industry Standard)
```bash
# Single config, command-line overrides:
python run.py --features entropy --model logistic
python run.py --features entropy --model svm
python run.py --features entropy vowel_ratio --entangled
python run.py --features entropy vowel_ratio
```

**Benefits:**
- ✅ One config file instead of 27
- ✅ Clear, explicit command-line interface
- ✅ Easy to script and automate
- ✅ Follows patterns from major ML frameworks
- ✅ Auto-generates descriptive output filenames

## 🔧 Advanced: Scripting Experiments

Create experiment sweeps easily:

```bash
#!/bin/bash
# run_all_experiments.sh

FEATURES=("entropy" "vowel_ratio" "syllable_complexity")
MODELS=("logistic" "svm")

for feature in "${FEATURES[@]}"; do
    for model in "${MODELS[@]}"; do
        echo "Running: $feature with $model"
        python run.py --features $feature --model $model
    done
done
```

## 📚 Examples from Industry

This pattern is used by:
- **PyTorch Lightning**: Base config + CLI overrides
- **Hugging Face Transformers**: Default config + `--override` arguments  
- **scikit-learn**: Parameter objects + keyword arguments
- **MLflow**: YAML config + parameter tracking

## 🗂️ Archived Configs

The old 27 config files are preserved in `experiments/configs/archive/` for reference but are no longer needed for normal usage.
