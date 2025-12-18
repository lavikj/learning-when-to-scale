#!/usr/bin/env python3
"""
Evaluate cascade routing results and generate plots.

This script loads experiment results and generates:
- Cost-quality curves
- Comparison tables
- Summary statistics

Usage:
    python scripts/04_evaluate.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cascade.config import CascadeConfig
from cascade.inference import load_results
from cascade.evaluation import (
    compute_baseline_results,
    compute_auc,
    plot_cost_quality_curve,
    print_results_table,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate cascade results")
    parser.add_argument(
        "--data-dir", type=str, default="data",
        help="Directory containing generation results"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory containing experiment results"
    )
    
    args = parser.parse_args()
    
    config = CascadeConfig(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
    )
    
    # Load generation results for baselines
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    
    print("Loading data...")
    test_results = load_results(data_dir / "test_results.json")
    
    # Load cascade results
    with open(output_dir / "cascade_results.json") as f:
        cascade_results = json.load(f)
    
    # Compute per-model statistics
    model_names = config.model_short_names
    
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
        print(f"  {name}: cost={cost:.6f}, quality={quality:.4f}")
    
    # Compute AUC for each strategy
    print("\n" + "=" * 60)
    print("Area Under Cost-Quality Curve (AUC)")
    print("=" * 60)
    
    # Get cost range for normalization
    all_costs = []
    for points in cascade_results.values():
        for cost, _ in points:
            all_costs.append(cost)
    for cost, _ in baselines.values():
        all_costs.append(cost)
    
    cost_range = (min(all_costs), max(all_costs))
    
    auc_results = {}
    for strategy, points in cascade_results.items():
        costs = [p[0] for p in points]
        qualities = [p[1] for p in points]
        strategy_auc = compute_auc(costs, qualities, cost_range)
        auc_results[strategy] = strategy_auc
        print(f"  {strategy}: AUC = {strategy_auc:.4f}")
    
    # Summary table
    print("\n" + "=" * 60)
    print("Summary Table")
    print("=" * 60)
    
    summary = {}
    
    # Add cascade strategies
    for strategy, points in cascade_results.items():
        if points:
            costs = [p[0] for p in points]
            qualities = [p[1] for p in points]
            summary[strategy] = {
                "min_cost": min(costs),
                "max_cost": max(costs),
                "min_quality": min(qualities),
                "max_quality": max(qualities),
                "AUC": auc_results[strategy],
            }
    
    # Add baselines
    for name, (cost, quality) in baselines.items():
        summary[f"Baseline: {name}"] = {
            "min_cost": cost,
            "max_cost": cost,
            "min_quality": quality,
            "max_quality": quality,
            "AUC": 0,  # Single point
        }
    
    print_results_table(summary)
    
    # Generate plot
    print("\n" + "=" * 60)
    print("Generating Cost-Quality Plot")
    print("=" * 60)
    
    # Convert cascade_results to proper format
    plot_results = {}
    for strategy, points in cascade_results.items():
        plot_results[strategy] = [(p[0], p[1]) for p in points]
    
    plot_cost_quality_curve(
        results=plot_results,
        baselines=baselines,
        title="Adaptive Cascade: Cost-Quality Tradeoff (TriviaQA)",
        save_path=output_dir / "cost_quality_curve.png",
    )
    
    # Save summary to JSON
    with open(output_dir / "evaluation_summary.json", "w") as f:
        # Convert numpy types for JSON serialization
        summary_json = {}
        for k, v in summary.items():
            summary_json[k] = {
                kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                for kk, vv in v.items()
            }
        json.dump(summary_json, f, indent=2)
    
    print(f"\nResults saved to {output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()

