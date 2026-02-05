# Complete Pipeline Guide

## Three Simple Commands

All three pipelines (Quantum, Classical, Traditional) use the same interface:

```bash
# 1. TRAIN
python run.py [options]

# 2. PREDICT  
python predict.py --model MODEL --config CONFIG --input INPUT --output OUTPUT

# 3. EVALUATE
python evaluate.py --config CONFIG
```

## Pipeline Types

### 1. Quantum Pipeline (Default)
Uses quantum circuit embeddings for feature transformation.
```bash
python run.py --pipeline quantum --features entropy vowel_ratio --entangled
```

### 2. Classical Pipeline  
Standard ML without quantum embeddings.
```bash
python run.py --pipeline classical --features entropy vowel_ratio
```

### 3. Traditional Pipeline
Baseline using standard NLP features only.
```bash
python experiments/train_traditional.py
```

## Complete Workflow Example

### Step 1: Train a Model

Train with default settings:
```bash
python run.py
```

Or customize:
```bash
python run.py \
    --features entropy vowel_ratio syllable_complexity \
    --entangled \
    --model svm \
    --pipeline quantum
```

**Output:**
- `models/model_*.pkl` - Trained classifier
- `results/predictions_*.csv` - Predictions on evaluation set
- `results/metrics_*.txt` - Performance metrics

### Step 2: Predict on New Data

Use the trained model to predict labels for new, unseen tokens:

```bash
python predict.py \
    --model models/model_entropy_vowel_ratio_not_entangled_svm_quantum.pkl \
    --config config.yaml \
    --input data/new_tokens.csv \
    --output results/new_predictions.csv
```

**Input format** (`data/new_tokens.csv`):
```csv
token
bonjou
mwen
pale
kreyòl
français
```

**Output** (`results/new_predictions.csv`):
```csv
token,predicted_label
bonjou,Creole
mwen,Creole
pale,Creole
kreyòl,Creole
français,Not_Creole
```

### Step 3: Evaluate Predictions

Evaluate any pipeline's predictions:

```bash
python evaluate.py --config config.yaml
```

This works for quantum, classical, and traditional pipelines!

## Quick Test with Sample Data

Test the entire pipeline with included sample data:

```bash
# 1. Train (30 seconds)
python run.py --config config.sample.yaml

# 2. Predict on new data
python predict.py \
    --model models/model_sample.pkl \
    --config config.sample.yaml \
    --input data/sample/test_sample.csv \
    --output results/test_predictions.csv

# 3. Check results
cat results/test_predictions.csv | head -10
```

## Model Persistence

Models are saved as `.pkl` files and include:
- Trained classifier (LogisticRegression or SVM)
- All hyperparameters
- Can be loaded and reused anytime

## Data Format Requirements

### Training Data
Two text files with raw tokens:
- `data/creole_dataset.txt`
- `data/french_dataset.txt`

### Evaluation Data
CSV with tokens and gold labels:
```csv
token,label
Lasézon,Creole
des,Not_Creole
oursins,Not_Creole
```

### Prediction Input
CSV with just tokens (labels optional):
```csv
token
word1
word2
word3
```

## Configuration

All pipelines use the same config structure:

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
  eval_gold: data/test.csv
  pred_out: results/predictions.csv
  model_out: models/model.pkl
  metrics_out: results/metrics.txt
```

## Summary

✅ **Train**: `run.py` or direct experiment scripts  
✅ **Predict**: `predict.py` for new data inference  
✅ **Evaluate**: `run_analysis*.py` for metrics  

All three pipelines (quantum/classical/traditional) are fully functional!
