#!/usr/bin/env python3
"""
Train Expected Reward Prediction (ERP) linear probes.

This script trains per-model linear probes that predict accuracy
from prompt embeddings.

Usage:
    python scripts/02_train_erp.py
    python scripts/02_train_erp.py --data-dir data --output-dir outputs
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cascade.config import CascadeConfig
from cascade.inference import load_results
from cascade.erp import ERPPredictor


def main():
    parser = argparse.ArgumentParser(description="Train ERP linear probes")
    parser.add_argument(
        "--data-dir", type=str, default="data",
        help="Directory containing generation results"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory to save trained models"
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0,
        help="Ridge regression regularization strength"
    )
    
    args = parser.parse_args()
    
    # Initialize config
    config = CascadeConfig(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
    )
    
    # Load generation results
    data_dir = Path(args.data_dir)
    print("Loading generation results...")
    
    train_results = load_results(data_dir / "train_results.json")
    test_results = load_results(data_dir / "test_results.json")
    
    print(f"Loaded {len(train_results)} train, {len(test_results)} test results")
    
    # Initialize ERP predictor
    erp = ERPPredictor(
        embedding_model=config.embedding_model,
        embedding_dim=config.embedding_dim,
    )
    
    # Train probes
    print("\nTraining ERP probes...")
    erp.fit(
        train_results=train_results,
        model_names=config.model_short_names,
        alpha=args.alpha,
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    metrics = erp.evaluate(test_results, config.model_short_names)
    
    print("\n" + "=" * 50)
    print("Test Set Metrics")
    print("=" * 50)
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name}:")
        print(f"  MSE: {model_metrics['mse']:.4f}")
        print(f"  Correlation: {model_metrics['correlation']:.4f}")
        print(f"  Binary Accuracy: {model_metrics['binary_accuracy']:.2%}")
    
    # Save trained predictor
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    erp.save(output_dir / "erp_predictor.pkl")
    
    print("\nDone!")


if __name__ == "__main__":
    main()

