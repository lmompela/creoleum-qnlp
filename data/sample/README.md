# Sample Data

This directory contains small sample datasets for testing and demonstration purposes.

## Files

- **`creole_sample.txt`** (8KB) - 100 lines of Haitian Creole text
- **`french_sample.txt`** (13KB) - 100 lines of French text  
- **`test_sample.csv`** (318B) - 20 test examples with labels

## Purpose

These files allow you to:
1. **Verify installation** - Test that the environment is set up correctly
2. **Quick experimentation** - Run fast experiments without large data downloads
3. **Reproduce results** - Others can replicate your exact experiments
4. **Learn the system** - Understand input/output formats

## Usage

### Quick Test Run

```bash
# Run with sample data
python run.py --config config.sample.yaml

# Or manually override paths
python run.py \
    --features entropy vowel_ratio \
    --config config.sample.yaml
```

### Expected Runtime

With sample data:
- Training: ~10-30 seconds
- Much faster than full dataset (which can take several minutes)

## Using Your Own Data

For production experiments, replace these with your full datasets in the `data/` directory root and use the main `config.yaml` file.

See the main README for data format specifications.
