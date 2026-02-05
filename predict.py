#!/usr/bin/env python3
"""
Prediction script for trained QNLP models.

Load a trained model and predict labels for new data.

Usage:
    python predict.py \
        --model models/model.pkl \
        --config config.yaml \
        --input data/new_data.csv \
        --output results/predictions.csv
"""

import argparse
import pickle
import pandas as pd
import numpy as np
import yaml

from features.feature_factory import get_feature_vector
from embeddings.embedding_factory import get_embedding


def load_model(model_path):
    """Load a trained classifier from pickle file."""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"✅ Model loaded from {model_path}")
    return model


def load_config(config_path):
    """Load configuration file."""
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg


def predict_tokens(tokens, features, entangled, model, pipeline_type="quantum"):
    """
    Predict labels for a list of tokens.
    
    Args:
        tokens: List of tokens to predict
        features: List of feature names to extract
        entangled: Whether to use entangled quantum circuits
        model: Trained classifier
        pipeline_type: "quantum" or "classical"
    
    Returns:
        List of predicted labels
    """
    # Extract features
    X = []
    for token in tokens:
        feature_vec = get_feature_vector(token, features)
        
        if pipeline_type == "quantum":
            # Apply quantum embedding
            num_features = len(feature_vec)
            quantum_emb = get_embedding(num_features, entangled=entangled)
            feature_vec = np.array(quantum_emb(feature_vec))
        
        X.append(feature_vec)
    
    X = np.array(X)
    
    # Predict
    predictions = model.predict(X)
    
    return predictions


def main():
    parser = argparse.ArgumentParser(
        description='Predict labels for new data using a trained QNLP model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--model',
        required=True,
        help='Path to trained model (.pkl file)'
    )
    
    parser.add_argument(
        '--config',
        required=True,
        help='Path to configuration file (for feature/embedding settings)'
    )
    
    parser.add_argument(
        '--input',
        required=True,
        help='Path to input CSV file with "token" column'
    )
    
    parser.add_argument(
        '--output',
        required=True,
        help='Path to output CSV file for predictions'
    )
    
    parser.add_argument(
        '--pipeline',
        choices=['quantum', 'classical'],
        help='Override pipeline type from config'
    )
    
    args = parser.parse_args()
    
    # Load model
    model = load_model(args.model)
    
    # Load config
    cfg = load_config(args.config)
    features = cfg['features']['include']
    entangled = cfg['embedding'].get('entangled', False)
    pipeline_type = args.pipeline or cfg.get('pipeline', 'quantum')
    
    print(f"Configuration:")
    print(f"  Features: {', '.join(features)}")
    print(f"  Entangled: {entangled}")
    print(f"  Pipeline: {pipeline_type}")
    
    # Load input data
    df = pd.read_csv(args.input)
    
    if 'token' not in df.columns:
        raise ValueError(f"Input CSV must have 'token' column. Found: {df.columns.tolist()}")
    
    tokens = df['token'].tolist()
    print(f"\n✅ Loaded {len(tokens)} tokens from {args.input}")
    
    # Predict
    print(f"🔮 Generating predictions...")
    predictions = predict_tokens(tokens, features, entangled, model, pipeline_type)
    
    # Save results
    df_output = pd.DataFrame({
        'token': tokens,
        'predicted_label': predictions
    })
    
    # Include original columns if they exist
    for col in df.columns:
        if col != 'token' and col not in df_output.columns:
            df_output[col] = df[col]
    
    df_output.to_csv(args.output, index=False)
    print(f"✅ Predictions saved to {args.output}")
    
    # Show sample
    print(f"\nSample predictions (first 10):")
    print(df_output.head(10).to_string(index=False))
    
    # Show label distribution
    print(f"\nPrediction distribution:")
    print(df_output['predicted_label'].value_counts().to_string())


if __name__ == '__main__':
    main()
