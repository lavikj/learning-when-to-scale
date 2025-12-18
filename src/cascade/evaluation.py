"""
Evaluation utilities for cascade routing experiments.

Computes cost-quality AUC curves and comparison metrics.
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import auc


@dataclass
class CascadeResult:
    """Result of running cascade routing on a query."""
    question: str
    models_called: List[str]  # Models that were actually called
    final_model: str  # Model whose answer was selected
    final_answer: str
    correct: bool
    total_cost: float


def compute_baseline_results(
    test_questions: List[str],
    test_accuracies: Dict[str, List[float]],  # model -> per-question accuracy
    test_costs: Dict[str, List[float]],  # model -> per-question cost
    model_names: List[str],
) -> Dict[str, Tuple[float, float]]:
    """
    Compute baseline results for comparison.
    
    Returns:
        Dict mapping strategy name to (avg_cost, avg_quality)
    """
    n = len(test_questions)
    
    results = {}
    
    # Always use smallest model
    smallest = model_names[0]
    results["smallest_only"] = (
        np.mean(test_costs[smallest]),
        np.mean(test_accuracies[smallest]),
    )
    
    # Always use largest model
    largest = model_names[-1]
    results["largest_only"] = (
        np.mean(test_costs[largest]),
        np.mean(test_accuracies[largest]),
    )
    
    # Random selection (uniform)
    random_cost = np.mean([
        np.mean([test_costs[m][i] for m in model_names])
        for i in range(n)
    ])
    random_quality = np.mean([
        np.mean([test_accuracies[m][i] for m in model_names])
        for i in range(n)
    ])
    results["random"] = (random_cost, random_quality)
    
    # Oracle: always pick best model per question
    oracle_costs = []
    oracle_qualities = []
    for i in range(n):
        best_model = max(model_names, key=lambda m: test_accuracies[m][i])
        oracle_costs.append(test_costs[best_model][i])
        oracle_qualities.append(test_accuracies[best_model][i])
    results["oracle"] = (np.mean(oracle_costs), np.mean(oracle_qualities))
    
    return results


def compute_pareto_frontier(
    costs: List[float],
    qualities: List[float],
) -> Tuple[List[float], List[float]]:
    """
    Compute Pareto frontier from cost-quality points.
    
    Returns:
        (frontier_costs, frontier_qualities) - points on the Pareto frontier
    """
    points = list(zip(costs, qualities))
    points.sort()  # Sort by cost
    
    frontier_costs = []
    frontier_qualities = []
    best_quality = -float('inf')
    
    for cost, quality in points:
        if quality > best_quality:
            frontier_costs.append(cost)
            frontier_qualities.append(quality)
            best_quality = quality
    
    return frontier_costs, frontier_qualities


def compute_auc(
    costs: List[float],
    qualities: List[float],
    cost_range: Optional[Tuple[float, float]] = None,
) -> float:
    """
    Compute Area Under the Cost-Quality curve.
    
    Higher AUC = better (more quality for less cost)
    
    Args:
        costs: List of cost values
        qualities: List of quality values
        cost_range: Optional (min_cost, max_cost) to normalize
    
    Returns:
        AUC value
    """
    if len(costs) < 2:
        return 0.0
    
    # Get Pareto frontier
    frontier_costs, frontier_qualities = compute_pareto_frontier(costs, qualities)
    
    if len(frontier_costs) < 2:
        return 0.0
    
    # Normalize costs if range provided
    if cost_range is not None:
        min_cost, max_cost = cost_range
        frontier_costs = [(c - min_cost) / (max_cost - min_cost) for c in frontier_costs]
    
    # Compute AUC
    return auc(frontier_costs, frontier_qualities)


def plot_cost_quality_curve(
    results: Dict[str, List[Tuple[float, float]]],  # strategy -> [(cost, quality), ...]
    baselines: Dict[str, Tuple[float, float]],  # strategy -> (cost, quality)
    title: str = "Cost-Quality Tradeoff",
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 6),
):
    """
    Plot cost-quality curves for different strategies.
    
    Args:
        results: Dict mapping strategy name to list of (cost, quality) points
        baselines: Dict mapping baseline name to single (cost, quality) point
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results) + len(baselines)))
    color_idx = 0
    
    # Plot strategies as lines
    for name, points in results.items():
        if not points:
            continue
        
        costs, qualities = zip(*points)
        frontier_costs, frontier_qualities = compute_pareto_frontier(list(costs), list(qualities))
        
        ax.plot(
            frontier_costs, frontier_qualities,
            'o-', color=colors[color_idx],
            label=name, linewidth=2, markersize=6,
        )
        color_idx += 1
    
    # Plot baselines as markers
    markers = ['s', '^', 'v', 'D', 'p']
    for i, (name, (cost, quality)) in enumerate(baselines.items()):
        ax.scatter(
            [cost], [quality],
            marker=markers[i % len(markers)],
            s=150, color=colors[color_idx],
            label=name, edgecolors='black', linewidth=1.5,
        )
        color_idx += 1
    
    ax.set_xlabel("Average Cost per Query", fontsize=12)
    ax.set_ylabel("Average Quality (Accuracy)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    # Set axis limits
    all_costs = []
    all_qualities = []
    for points in results.values():
        if points:
            c, q = zip(*points)
            all_costs.extend(c)
            all_qualities.extend(q)
    for c, q in baselines.values():
        all_costs.append(c)
        all_qualities.append(q)
    
    if all_costs:
        margin_x = (max(all_costs) - min(all_costs)) * 0.1
        margin_y = (max(all_qualities) - min(all_qualities)) * 0.1
        ax.set_xlim(min(all_costs) - margin_x, max(all_costs) + margin_x)
        ax.set_ylim(min(all_qualities) - margin_y, max(all_qualities) + margin_y)
    
    plt.tight_layout()
    
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()
    return fig


def print_results_table(
    results: Dict[str, Dict[str, float]],  # strategy -> {metric: value}
):
    """Print results in a formatted table."""
    if not results:
        print("No results to display")
        return
    
    # Get all metrics
    metrics = list(next(iter(results.values())).keys())
    
    # Header
    header = "Strategy".ljust(25)
    for m in metrics:
        header += m.ljust(15)
    print(header)
    print("-" * len(header))
    
    # Rows
    for strategy, metrics_dict in results.items():
        row = strategy.ljust(25)
        for m in metrics:
            val = metrics_dict.get(m, 0)
            if isinstance(val, float):
                row += f"{val:.4f}".ljust(15)
            else:
                row += str(val).ljust(15)
        print(row)

