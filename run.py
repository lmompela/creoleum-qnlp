#!/usr/bin/env python3
"""
Enhanced experiment runner with command-line config overrides.

Usage examples:
    # Use default config (all 3 features, no entanglement, logistic)
    python run.py
    
    # Override specific features
    python run.py --features entropy vowel_ratio --entangled
    
    # Change model type
    python run.py --model svm --features entropy
    
    # Classical pipeline instead of quantum
    python run.py --pipeline classical
    
    # Use custom config as base
    python run.py --config custom_config.yaml --entangled
"""

import argparse
import yaml
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.train_quantum import run_training as quantum_run_training
from experiments.train_classical import run_training as classical_run_training


def load_and_override_config(config_path, args):
    """Load base config and override with command-line arguments."""
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # Override features if specified
    if args.features:
        cfg['features']['include'] = args.features
    
    # Override entanglement
    if args.entangled is not None:
        cfg['embedding']['entangled'] = args.entangled
    
    # Override model type
    if args.model:
        cfg['model'] = args.model
    
    # Override pipeline type
    if args.pipeline:
        cfg['pipeline'] = args.pipeline
    
    # Auto-generate output paths based on configuration
    if args.auto_paths:
        feature_str = '_'.join(cfg['features']['include'])
        entangled_str = 'entangled' if cfg['embedding'].get('entangled') else 'not_entangled'
        model_str = cfg['model']
        pipeline_str = cfg['pipeline']
        
        base_name = f"{feature_str}_{entangled_str}_{model_str}_{pipeline_str}"
        cfg['paths']['pred_out'] = f"results/predictions_{base_name}.csv"
        cfg['paths']['model_out'] = f"models/model_{base_name}.pkl"
        cfg['paths']['metrics_out'] = f"results/metrics_{base_name}.txt"
    
    return cfg


def main():
    parser = argparse.ArgumentParser(
        description='Run QNLP experiments with flexible configuration',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--config', 
        default='config.yaml',
        help='Path to base configuration file (default: config.yaml)'
    )
    
    parser.add_argument(
        '--features',
        nargs='+',
        choices=['entropy', 'vowel_ratio', 'syllable_complexity'],
        help='Features to use (overrides config file)'
    )
    
    parser.add_argument(
        '--entangled',
        action='store_true',
        default=None,
        help='Enable quantum entanglement'
    )
    
    parser.add_argument(
        '--no-entangled',
        dest='entangled',
        action='store_false',
        help='Disable quantum entanglement'
    )
    
    parser.add_argument(
        '--model',
        choices=['logistic', 'svm'],
        help='Model type (overrides config file)'
    )
    
    parser.add_argument(
        '--pipeline',
        choices=['quantum', 'classical'],
        help='Pipeline type (overrides config file)'
    )
    
    parser.add_argument(
        '--auto-paths',
        action='store_true',
        default=True,
        help='Auto-generate output paths based on config (default: True)'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print configuration without running experiment'
    )
    
    args = parser.parse_args()
    
    # Load and override configuration
    cfg = load_and_override_config(args.config, args)
    
    # Print configuration
    print("=" * 60)
    print("EXPERIMENT CONFIGURATION")
    print("=" * 60)
    print(yaml.dump(cfg, default_flow_style=False))
    print("=" * 60)
    
    if args.dry_run:
        print("\n[DRY RUN] Configuration validated. Exiting without training.")
        return
    
    # Run appropriate pipeline
    pipeline = cfg.get('pipeline', 'quantum').lower()
    
    if pipeline == 'quantum':
        print("\n🔬 Running quantum pipeline...")
        quantum_run_training(cfg)
    elif pipeline == 'classical':
        print("\n📊 Running classical pipeline...")
        classical_run_training(cfg)
    else:
        print(f"❌ Unknown pipeline: {pipeline}")
        sys.exit(1)
    
    print("\n✅ Experiment complete!")


if __name__ == '__main__':
    main()
