#!/usr/bin/env python3
"""
Generate model responses for TriviaQA examples.

This script generates responses from all models in the cascade pool,
saving both greedy and sampled outputs for later use.

Usage:
    # Using Modal GPUs (recommended)
    python scripts/01_generate_responses.py --use-modal
    
    # Local inference (slower, for testing)
    python scripts/01_generate_responses.py --local
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cascade.config import CascadeConfig
from cascade.data import TriviaQADataset
from cascade.inference import run_modal_inference, run_local_inference, save_results


def main():
    parser = argparse.ArgumentParser(description="Generate model responses")
    parser.add_argument(
        "--use-modal", action="store_true",
        help="Use Modal GPUs for inference"
    )
    parser.add_argument(
        "--local", action="store_true",
        help="Run inference locally (CPU/MPS)"
    )
    parser.add_argument(
        "--num-samples", type=int, default=500,
        help="Number of TriviaQA samples to use"
    )
    parser.add_argument(
        "--batch-size", type=int, default=10,
        help="Batch size for Modal inference"
    )
    parser.add_argument(
        "--output-dir", type=str, default="data",
        help="Output directory for results"
    )
    
    args = parser.parse_args()
    
    if not args.use_modal and not args.local:
        print("Error: Must specify --use-modal or --local")
        sys.exit(1)
    
    # Initialize config
    config = CascadeConfig(
        num_samples=args.num_samples,
        data_dir=Path(args.output_dir),
    )
    
    # Load dataset
    print("Loading TriviaQA dataset...")
    dataset = TriviaQADataset(
        num_samples=config.num_samples,
        train_split=config.train_split,
        seed=config.random_seed,
    )
    
    # Get few-shot examples from training set
    few_shot_examples = dataset.get_few_shot_examples(config.num_few_shot)
    
    # Get examples to process
    train_examples = dataset.get_train_data()
    test_examples = dataset.get_test_data()
    
    print(f"\nProcessing {len(train_examples)} train + {len(test_examples)} test examples")
    print(f"Using {len(few_shot_examples)} few-shot examples")
    print(f"Models: {config.model_short_names}")
    
    # Run inference with checkpointing
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_checkpoint = output_dir / "train_results_checkpoint.json"
    test_checkpoint = output_dir / "test_results_checkpoint.json"
    
    if args.use_modal:
        print("\nRunning inference on Modal GPUs...")
        print("(Checkpoints saved after each model - safe to resume if interrupted)")
        
        print("\n=== Training Set ===")
        train_results = run_modal_inference(
            examples=train_examples,
            config=config,
            few_shot_examples=few_shot_examples,
            batch_size=args.batch_size,
            checkpoint_path=train_checkpoint,
        )
        
        print("\n=== Test Set ===")
        test_results = run_modal_inference(
            examples=test_examples,
            config=config,
            few_shot_examples=few_shot_examples,
            batch_size=args.batch_size,
            checkpoint_path=test_checkpoint,
        )
    else:
        print("\nRunning inference locally...")
        
        print("\n=== Training Set ===")
        train_results = run_local_inference(
            examples=train_examples,
            config=config,
            few_shot_examples=few_shot_examples,
        )
        
        print("\n=== Test Set ===")
        test_results = run_local_inference(
            examples=test_examples,
            config=config,
            few_shot_examples=few_shot_examples,
        )
    
    # Save results
    output_dir = Path(args.output_dir)
    save_results(train_results, output_dir / "train_results.json")
    save_results(test_results, output_dir / "test_results.json")
    
    # Print summary statistics
    print("\n" + "=" * 50)
    print("Summary Statistics")
    print("=" * 50)
    
    for split_name, results in [("Train", train_results), ("Test", test_results)]:
        print(f"\n{split_name} Set:")
        for model_name in config.model_short_names:
            accuracies = [
                r.model_responses.get(model_name, {}).get("accuracy", 0)
                for r in results
            ]
            avg_acc = sum(accuracies) / len(accuracies) if accuracies else 0
            print(f"  {model_name}: {avg_acc:.2%} accuracy")
    
    print("\nDone!")


if __name__ == "__main__":
    main()

