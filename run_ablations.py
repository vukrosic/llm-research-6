#!/usr/bin/env python3
"""
Ablation Study Runner

This script provides an easy interface to run ablation studies on the LLM model.
You can run individual experiments or all experiments at once.

Usage:
    python run_ablations.py                    # Run all experiments
    python run_ablations.py --experiment baseline  # Run specific experiment
    python run_ablations.py --list             # List all available experiments
    python run_ablations.py --analyze          # Analyze existing results
"""

import argparse
import sys
import os
from ablation_studies import (
    create_ablation_experiments, AblationConfig, ModelConfig,
    run_ablation_experiment, analyze_ablation_results
)

def list_experiments():
    """List all available ablation experiments"""
    experiments = create_ablation_experiments()

    # Add baseline
    baseline_config = AblationConfig(
        name="baseline",
        description="Original model configuration",
        base_config=ModelConfig()
    )
    experiments.insert(0, baseline_config)

    print("\n🔬 Available Ablation Experiments:")
    print("=" * 80)

    for i, exp in enumerate(experiments, 1):
        print("2d")
        print(f"         {exp.description}")
        print()

def run_single_experiment(experiment_name: str):
    """Run a single ablation experiment"""
    experiments = create_ablation_experiments()

    # Add baseline
    baseline_config = AblationConfig(
        name="baseline",
        description="Original model configuration",
        base_config=ModelConfig()
    )
    experiments.insert(0, baseline_config)

    # Find the experiment
    experiment = None
    for exp in experiments:
        if exp.name == experiment_name:
            experiment = exp
            break

    if experiment is None:
        print(f"❌ Experiment '{experiment_name}' not found!")
        list_experiments()
        return

    # Create results directory
    experiment_dir = "ablation_results"
    os.makedirs(experiment_dir, exist_ok=True)

    # Run the experiment
    print(f"🚀 Running experiment: {experiment.name}")
    result = run_ablation_experiment(experiment, experiment_dir)

    if 'error' not in result:
        print("✅ Experiment completed successfully!")
        print(".4f"
              ".4f"
              ".2f")
    else:
        print(f"❌ Experiment failed: {result['error']}")

def run_all_experiments(max_experiments: int = None):
    """Run all ablation experiments"""
    experiments = create_ablation_experiments()

    # Add baseline
    baseline_config = AblationConfig(
        name="baseline",
        description="Original model configuration",
        base_config=ModelConfig()
    )
    experiments.insert(0, baseline_config)

    if max_experiments:
        experiments = experiments[:max_experiments]
        print(f"🔬 Running first {max_experiments} experiments...")
    else:
        print(f"🔬 Running all {len(experiments)} experiments...")
        print("⚠️  This may take a long time. Consider using --max N to limit the number of experiments.")

    # Create results directory
    experiment_dir = "ablation_results"
    os.makedirs(experiment_dir, exist_ok=True)

    results = []
    successful_runs = 0

    for i, experiment in enumerate(experiments):
        print(f"\n📊 Experiment {i+1}/{len(experiments)}: {experiment.name}")
        result = run_ablation_experiment(experiment, experiment_dir)
        results.append(result)

        if 'error' not in result:
            successful_runs += 1
            print(".4f"        else:
            print(f"❌ Failed: {result['error']}")

    print(f"\n🎉 Completed {successful_runs}/{len(experiments)} experiments successfully!")

    # Analyze results
    analyze_ablation_results(experiment_dir)

def main():
    parser = argparse.ArgumentParser(
        description="Run ablation studies on LLM model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument('--experiment', '-e', type=str,
                       help='Run specific experiment by name')
    parser.add_argument('--list', '-l', action='store_true',
                       help='List all available experiments')
    parser.add_argument('--analyze', '-a', action='store_true',
                       help='Analyze existing results')
    parser.add_argument('--max', '-m', type=int,
                       help='Maximum number of experiments to run (when running all)')
    parser.add_argument('--results-dir', '-d', type=str, default='ablation_results',
                       help='Directory to store results (default: ablation_results)')

    args = parser.parse_args()

    if args.list:
        list_experiments()
        return

    if args.analyze:
        analyze_ablation_results(args.results_dir)
        return

    if args.experiment:
        run_single_experiment(args.experiment)
        return

    # Default: run all experiments
    run_all_experiments(args.max)

if __name__ == "__main__":
    main()
