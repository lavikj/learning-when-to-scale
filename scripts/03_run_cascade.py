#!/usr/bin/env python3
"""
Run cascade routing experiments.

This script runs cascade routing with different quality estimators
and lambda values to generate cost-quality curves.

Usage:
    python scripts/03_run_cascade.py
    python scripts/03_run_cascade.py --use-modal  # For SE computation on GPU
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Add cascade-routing to path
CASCADE_ROUTING_PATH = Path(__file__).parent.parent / "related-works" / "cascade-routing" / "src"
sys.path.insert(0, str(CASCADE_ROUTING_PATH))

from selection.cascade_router import CascadeRouter
from selection.lambda_strategy import ConstantStrategy

from cascade.config import CascadeConfig
from cascade.inference import load_results, GenerationResult
from cascade.erp import ERPPredictor
from cascade.semantic_entropy import SemanticEntropyComputer
from cascade.quality_computers import (
    ERPQualityComputer,
    SemanticEntropyQualityComputer,
    CombinedQualityComputer,
    GroundTruthQualityComputer,
)
from cascade.cost_computer import TokenCostComputer, ConstantCostComputer


def prepare_data_for_cascade(
    results: List[GenerationResult],
    model_names: List[str],
) -> tuple:
    """
    Convert GenerationResult list to format expected by cascade router.
    
    Returns:
        questions: List of question strings
        model_answers: List[List[Dict]] - model_answers[i][j] = answer info
        ground_truth_qualities: Dict[question -> Dict[model -> accuracy]]
        ground_truth_costs: Dict[question -> Dict[model -> cost]]
    """
    questions = []
    model_answers = []
    ground_truth_qualities = {}
    ground_truth_costs = {}
    
    for r in results:
        questions.append(r.question)
        
        # Build model_answers row
        row = []
        for model_name in model_names:
            if model_name in r.model_responses:
                row.append(r.model_responses[model_name])
            else:
                row.append(None)
        model_answers.append(row)
        
        # Build ground truth
        gt_q = {}
        gt_c = {}
        for model_name in model_names:
            if model_name in r.model_responses:
                resp = r.model_responses[model_name]
                gt_q[model_name] = resp.get("accuracy", 0.0)
                # Estimate cost from tokens
                input_tokens = resp.get("input_tokens", 100)
                output_tokens = resp.get("output_tokens", 30)
                gt_c[model_name] = (input_tokens + output_tokens) / 1000 * 0.001
        
        ground_truth_qualities[r.question] = gt_q
        ground_truth_costs[r.question] = gt_c
    
    return questions, model_answers, ground_truth_qualities, ground_truth_costs


def run_cascade_experiment(
    quality_computer,
    cost_computer,
    model_names: List[str],
    train_questions: List[str],
    train_model_answers: List[List[Dict]],
    test_questions: List[str],
    test_model_answers: List[List[Dict]],
    test_gt_qualities: Dict,
    test_gt_costs: Dict,
    lambda_values: List[float],
) -> List[tuple]:
    """
    Run cascade routing for different lambda values.
    
    Returns:
        List of (avg_cost, avg_quality) tuples
    """
    results = []
    
    for max_cost in lambda_values:
        # Create cascade router
        router = CascadeRouter(
            quality_computer=quality_computer,
            cost_computer=cost_computer,
            models=model_names,
            max_expected_cost=max_cost,
            strategies=[ConstantStrategy(max_lambda=10000)],
            force_order=True,
            cascade=False,  # Use full cascade routing
        )
        
        # Fit on training data
        # For fitting, we need to convert ground truth to arrays
        train_gt_q = np.array([
            [train_model_answers[i][j].get("accuracy", 0) if train_model_answers[i][j] else 0
             for j in range(len(model_names))]
            for i in range(len(train_questions))
        ])
        train_gt_c = np.array([
            [(train_model_answers[i][j].get("input_tokens", 100) + 
              train_model_answers[i][j].get("output_tokens", 30)) / 1000 * 0.001
             if train_model_answers[i][j] else 0.0001
             for j in range(len(model_names))]
            for i in range(len(train_questions))
        ])
        
        router.fit(
            train_questions,
            train_model_answers,
            ground_truth_qualities=train_gt_q,
            ground_truth_costs=train_gt_c,
        )
        
        # Evaluate on test data
        total_cost = 0
        total_quality = 0
        
        for i, q in enumerate(test_questions):
            # Simulate cascade execution
            current_answers = [None] * len(model_names)
            models_called = []
            
            while True:
                # Get next model to call
                next_models = router.predict([q], [current_answers])
                next_model = next_models[0]
                
                if next_model is None:
                    break
                
                # "Call" the model (use cached answer)
                model_idx = model_names.index(next_model)
                current_answers[model_idx] = test_model_answers[i][model_idx]
                models_called.append(next_model)
                
                if len(models_called) >= len(model_names):
                    break
            
            # Select final answer
            selected_models = router.select_answer([q], [current_answers])
            selected_model = selected_models[0] if selected_models else model_names[0]
            
            # Get quality and cost
            quality = test_gt_qualities.get(q, {}).get(selected_model, 0)
            cost = sum(test_gt_costs.get(q, {}).get(m, 0) for m in models_called)
            
            total_cost += cost
            total_quality += quality
        
        avg_cost = total_cost / len(test_questions)
        avg_quality = total_quality / len(test_questions)
        
        results.append((avg_cost, avg_quality))
        print(f"  max_cost={max_cost:.6f}: cost={avg_cost:.6f}, quality={avg_quality:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run cascade routing experiments")
    parser.add_argument(
        "--data-dir", type=str, default="data",
        help="Directory containing generation results"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory to save results"
    )
    parser.add_argument(
        "--use-modal", action="store_true",
        help="Use Modal for semantic entropy computation"
    )
    
    args = parser.parse_args()
    
    # Initialize config
    config = CascadeConfig(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
    )
    
    # Load data
    data_dir = Path(args.data_dir)
    print("Loading data...")
    
    train_results = load_results(data_dir / "train_results.json")
    test_results = load_results(data_dir / "test_results.json")
    
    # Load ERP predictor
    output_dir = Path(args.output_dir)
    erp = ERPPredictor.load(output_dir / "erp_predictor.pkl")
    
    # Initialize semantic entropy computer
    se_computer = SemanticEntropyComputer(
        use_modal=args.use_modal,
        strict_entailment=config.strict_entailment,
    )
    
    # Prepare data
    model_names = config.model_short_names
    
    train_questions, train_model_answers, train_gt_q, train_gt_c = \
        prepare_data_for_cascade(train_results, model_names)
    
    test_questions, test_model_answers, test_gt_q, test_gt_c = \
        prepare_data_for_cascade(test_results, model_names)
    
    print(f"Train: {len(train_questions)}, Test: {len(test_questions)}")
    
    # Lambda values to try (cost budgets)
    lambda_values = [0.00001, 0.00005, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005]
    
    # Initialize cost computer
    cost_computer = TokenCostComputer(
        model_configs=config.models,
        default_input_tokens=100,
        default_output_tokens=30,
    )
    
    all_results = {}
    
    # Experiment 1: ERP-based routing
    print("\n" + "=" * 50)
    print("Experiment 1: ERP Quality Computer")
    print("=" * 50)
    
    erp_quality = ERPQualityComputer(
        erp_predictor=erp,
        model_names=model_names,
    )
    
    erp_results = run_cascade_experiment(
        quality_computer=erp_quality,
        cost_computer=cost_computer,
        model_names=model_names,
        train_questions=train_questions,
        train_model_answers=train_model_answers,
        test_questions=test_questions,
        test_model_answers=test_model_answers,
        test_gt_qualities=test_gt_q,
        test_gt_costs=test_gt_c,
        lambda_values=lambda_values,
    )
    all_results["ERP"] = erp_results
    
    # Experiment 2: Semantic Entropy-based routing
    print("\n" + "=" * 50)
    print("Experiment 2: Semantic Entropy Quality Computer")
    print("=" * 50)
    
    se_quality = SemanticEntropyQualityComputer(
        semantic_entropy_computer=se_computer,
        model_names=model_names,
    )
    
    se_results = run_cascade_experiment(
        quality_computer=se_quality,
        cost_computer=cost_computer,
        model_names=model_names,
        train_questions=train_questions,
        train_model_answers=train_model_answers,
        test_questions=test_questions,
        test_model_answers=test_model_answers,
        test_gt_qualities=test_gt_q,
        test_gt_costs=test_gt_c,
        lambda_values=lambda_values,
    )
    all_results["Semantic Entropy"] = se_results
    
    # Experiment 3: Combined ERP + SE
    print("\n" + "=" * 50)
    print("Experiment 3: Combined (ERP + SE) Quality Computer")
    print("=" * 50)
    
    combined_quality = CombinedQualityComputer(
        erp_predictor=erp,
        semantic_entropy_computer=se_computer,
        model_names=model_names,
        se_weight=0.3,
    )
    
    combined_results = run_cascade_experiment(
        quality_computer=combined_quality,
        cost_computer=cost_computer,
        model_names=model_names,
        train_questions=train_questions,
        train_model_answers=train_model_answers,
        test_questions=test_questions,
        test_model_answers=test_model_answers,
        test_gt_qualities=test_gt_q,
        test_gt_costs=test_gt_c,
        lambda_values=lambda_values,
    )
    all_results["Combined (ERP + SE)"] = combined_results
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "cascade_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to {output_dir / 'cascade_results.json'}")


if __name__ == "__main__":
    main()

