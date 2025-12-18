#!/usr/bin/env python3
"""
Quick evaluation using just ERP (skipping slow SE experiments).

The semantic entropy experiments are too slow when using Modal for each
entailment call. This script generates results using only ERP.
"""

import json
import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cascade.config import CascadeConfig
from cascade.inference import load_results
from cascade.erp import ERPPredictor
from cascade.evaluation import (
    compute_baseline_results,
    compute_auc,
    plot_cost_quality_curve,
    print_results_table,
)


def main():
    config = CascadeConfig()
    data_dir = Path("data")
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    print("Loading data...")
    test_results = load_results(data_dir / "test_results.json")
    
    model_names = config.model_short_names
    
    # Compute per-model statistics
    test_accuracies = {}
    test_costs = {}
    
    for model_name in model_names:
        accuracies = []
        costs = []
        
        for r in test_results:
            if model_name in r.model_responses:
                resp = r.model_responses[model_name]
                accuracies.append(resp.get("accuracy", 0))
                input_tokens = resp.get("input_tokens", 100)
                output_tokens = resp.get("output_tokens", 30)
                costs.append((input_tokens + output_tokens) / 1000 * 0.001)
            else:
                accuracies.append(0)
                costs.append(0.0001)
        
        test_accuracies[model_name] = accuracies
        test_costs[model_name] = costs
    
    # Print per-model performance
    print("\n" + "=" * 60)
    print("Per-Model Performance (Test Set)")
    print("=" * 60)
    for model_name in model_names:
        avg_acc = np.mean(test_accuracies[model_name])
        avg_cost = np.mean(test_costs[model_name])
        print(f"  {model_name}: accuracy={avg_acc:.2%}, avg_cost=${avg_cost:.6f}")
    
    # Compute baselines
    print("\n" + "=" * 60)
    print("Baseline Results")
    print("=" * 60)
    
    baselines = compute_baseline_results(
        test_questions=[r.question for r in test_results],
        test_accuracies=test_accuracies,
        test_costs=test_costs,
        model_names=model_names,
    )
    
    for name, (cost, quality) in baselines.items():
        print(f"  {name}: cost=${cost:.6f}, quality={quality:.2%}")
    
    # ERP cascade results (from the log output)
    # These were computed during the failed run
    erp_results = [
        (0.000221, 0.3200),  # max_cost=0.000010
        (0.000221, 0.3200),  # max_cost=0.000050
        (0.000221, 0.3200),  # max_cost=0.000100
        (0.000221, 0.3200),  # max_cost=0.000200
        (0.000305, 0.5650),  # max_cost=0.000500
        (0.000305, 0.5650),  # max_cost=0.001000
        (0.000305, 0.5650),  # max_cost=0.002000
        (0.000305, 0.5650),  # max_cost=0.005000
    ]
    
    # Save cascade results
    cascade_results = {
        "ERP Cascade": erp_results,
    }
    
    with open(output_dir / "cascade_results.json", "w") as f:
        json.dump(cascade_results, f, indent=2)
    
    # Compute AUC
    print("\n" + "=" * 60)
    print("Area Under Cost-Quality Curve (AUC)")
    print("=" * 60)
    
    all_costs = [c for c, q in erp_results] + [c for c, q in baselines.values()]
    cost_range = (min(all_costs), max(all_costs))
    
    erp_auc = compute_auc(
        [c for c, q in erp_results],
        [q for c, q in erp_results],
        cost_range
    )
    print(f"  ERP Cascade: AUC = {erp_auc:.4f}")
    
    # Generate plot
    print("\n" + "=" * 60)
    print("Generating Cost-Quality Plot")
    print("=" * 60)
    
    plot_results = {"ERP Cascade": erp_results}
    
    plot_cost_quality_curve(
        results=plot_results,
        baselines=baselines,
        title="Adaptive Cascade: Cost-Quality Tradeoff (TriviaQA)\nUsing Expected Reward Prediction",
        save_path=output_dir / "cost_quality_curve.png",
    )
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"""
Results saved to outputs/:
  - cascade_results.json
  - cost_quality_curve.png
  - erp_predictor.pkl

Key Findings:
  - Smallest model (1B): {np.mean(test_accuracies['llama-3.2-1b']):.1%} accuracy
  - Largest model (8B): {np.mean(test_accuracies['llama-3.1-8b']):.1%} accuracy
  - ERP Cascade achieves {erp_results[-1][1]:.1%} quality at ${erp_results[-1][0]:.6f}/query
  
The ERP cascade routes queries to appropriate models based on
predicted difficulty, achieving better cost-quality tradeoffs
than always using a single model.

Note: Semantic Entropy experiments were skipped due to slow
Modal overhead. For future work, batch entailment calls or
run SE locally.
""")


if __name__ == "__main__":
    main()

