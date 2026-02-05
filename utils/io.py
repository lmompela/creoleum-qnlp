import pandas as pd
import json 
import yaml
import os

def load_config(path: str) -> dict:
    """
    Load an experiment configuration from a YAML or JSON file.
    """
    ext = os.path.splitext(path)[1].lower()
    with open(path, 'r') as f:
        if ext in ('.yaml', '.yml'):
            return yaml.safe_load(f)
        elif ext == '.json':
            return json.load(f)
        else:
            # try YAML first, then JSON as a fallback
            text = f.read()
            try:
                return yaml.safe_load(text)
            except yaml.YAMLError:
                return json.loads(text)

def save_predictions(tokens, preds, output_path: str) -> None:
    """
    Given parallel lists of tokens and predicted labels, write them to CSV.
    Called at the end of evaluate.run_eval or in the orchestrator.
    """
    df = pd.DataFrame({'token': tokens, 'predicted_label': preds})
    df.to_csv(output_path, index=False)
    print(f"✅ Predictions written to {output_path}")
