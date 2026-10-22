#!/usr/bin/env python3
"""
Generate Cross-Validation report with mean ± std metrics and visualizations.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os
from pathlib import Path

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

OUTPUT_DIR = Path("output")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

def load_cv_results(json_path):
    """Load CV results from JSON."""
    with open(json_path, 'r') as f:
        return json.load(f)

def generate_cv_report(cv_data, output_path):
    """Generate detailed CV report as CSV and summary."""
    
    # Per-fold metrics
    fold_rows = []
    for fold in cv_data['folds']:
        fold_num = fold['fold'] + 1
        
        # Polarity metrics
        for metric, value in fold['polarity'].items():
            fold_rows.append({
                'fold': fold_num,
                'seed': fold['seed'],
                'task': 'polarity',
                'metric': metric,
                'value': value
            })
        
        # Type metrics
        for metric, value in fold['type'].items():
            fold_rows.append({
                'fold': fold_num,
                'seed': fold['seed'],
                'task': 'type',
                'metric': metric,
                'value': value
            })
        
        # Binary metrics
        for class_key, metrics in fold['binary'].items():
            for metric, value in metrics.items():
                fold_rows.append({
                    'fold': fold_num,
                    'seed': fold['seed'],
                    'task': 'binary',
                    'class': class_key,
                    'metric': metric,
                    'value': value
                })
    
    # Create DataFrames
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(output_path / "cv_fold_metrics.csv", index=False, float_format='%.6f')
    
    # Summary statistics (mean ± std)
    summary_rows = []
    
    # Polarity summary
    for metric in ['accuracy', 'f1Macro', 'f1Weighted', 'precisionMacro', 'recallMacro']:
        values = [f['polarity'][metric] for f in cv_data['folds']]
        summary_rows.append({
            'task': 'polarity',
            'metric': metric,
            'mean': np.mean(values),
            'std': np.std(values, ddof=1),
            'min': np.min(values),
            'max': np.max(values)
        })
    
    # Type summary
    for metric in ['accuracy', 'f1Macro', 'f1Weighted', 'precisionMacro', 'recallMacro']:
        values = [f['type'][metric] for f in cv_data['folds']]
        summary_rows.append({
            'task': 'type',
            'metric': metric,
            'mean': np.mean(values),
            'std': np.std(values, ddof=1),
            'min': np.min(values),
            'max': np.max(values)
        })
    
    # Binary summary per class
    all_classes = set()
    for fold in cv_data['folds']:
        all_classes.update(fold['binary'].keys())
    
    for class_key in sorted(all_classes):
        for metric in ['auc', 'f1', 'precision', 'recall', 'accuracy']:
            values = [fold['binary'][class_key][metric] for fold in cv_data['folds'] if class_key in fold['binary']]
            if values:
                summary_rows.append({
                    'task': 'binary',
                    'class': class_key,
                    'metric': metric,
                    'mean': np.mean(values),
                    'std': np.std(values, ddof=1),
                    'min': np.min(values),
                    'max': np.max(values)
                })
    
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_path / "cv_summary_metrics.csv", index=False, float_format='%.6f')
    
    # Print summary
    print("\n=== CV SUMMARY (Mean ± Std) ===")
    for _, row in summary_df.iterrows():
        if row['task'] == 'polarity' or row['task'] == 'type':
            print(f"  {row['task']} {row['metric']}: {row['mean']:.4f} ± {row['std']:.4f}")
        else:
            print(f"  {row['task']} {row['class']} {row['metric']}: {row['mean']:.4f} ± {row['std']:.4f}")
    
    return fold_df, summary_df

def plot_cv_boxplots(cv_data, save_path):
    """Create boxplots for CV metrics across folds."""
    
    # Prepare data for boxplots
    polarity_data = []
    type_data = []
    
    for fold in cv_data['folds']:
        for metric in ['accuracy', 'f1Macro', 'f1Weighted', 'precisionMacro', 'recallMacro']:
            polarity_data.append({'fold': fold['fold']+1, 'metric': metric, 'value': fold['polarity'][metric]})
            type_data.append({'fold': fold['fold']+1, 'metric': metric, 'value': fold['type'][metric]})
    
    pol_df = pd.DataFrame(polarity_data)
    type_df = pd.DataFrame(type_data)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Polarity boxplot
    sns.boxplot(data=pol_df, x='metric', y='value', ax=axes[0], palette='Set2')
    axes[0].set_title('Polarity Metrics Across 5 Folds', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Metric')
    axes[0].set_ylabel('Value')
    axes[0].grid(True, alpha=0.3)
    
    # Type boxplot
    sns.boxplot(data=type_df, x='metric', y='value', ax=axes[1], palette='Set3')
    axes[1].set_title('Type Metrics Across 5 Folds', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Metric')
    axes[1].set_ylabel('Value')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved CV boxplots to {save_path}")

def main():
    print("Generating CV report...")
    
    cv_path = Path("output/cv_results.json")
    if not cv_path.exists():
        print(f"CV results not found at {cv_path}")
        return
    
    cv_data = load_cv_results(cv_path)
    
    fold_df, summary_df = generate_cv_report(cv_data, OUTPUT_DIR)
    plot_cv_boxplots(cv_data, PLOTS_DIR / "cv_boxplots.png")
    
    print(f"\nReports saved to {OUTPUT_DIR}/")
    print(f"  - cv_fold_metrics.csv")
    print(f"  - cv_summary_metrics.csv")
    print(f"  - plots/cv_boxplots.png")

if __name__ == "__main__":
    main()