#!/usr/bin/env python3
"""
Generate learning curves visualizations from JSON output.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 12

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

def load_learning_curves(json_path):
    """Load learning curves from JSON."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def plot_fusion_learning_curves(data, task_name, save_path):
    """Plot learning curves for fusion models (Polarity/Type)."""
    curves = data.get(task_name, [])
    if not curves:
        print(f"No data for {task_name}")
        return
    
    df = pd.DataFrame(curves)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{task_name.capitalize()} Learning Curves', fontsize=16, fontweight='bold')
    
    # Accuracy vs Iteration
    axes[0, 0].plot(df['iteration'], df['trainAccuracy'], 'o-', label='Train', linewidth=2, markersize=8)
    axes[0, 0].plot(df['iteration'], df['valAccuracy'], 's-', label='Validation', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('Max Iterations')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_title('Accuracy vs Iterations')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # F1 Macro vs Iteration
    axes[0, 1].plot(df['iteration'], df['trainF1Macro'], 'o-', label='Train', linewidth=2, markersize=8)
    axes[0, 1].plot(df['iteration'], df['valF1Macro'], 's-', label='Validation', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('Max Iterations')
    axes[0, 1].set_ylabel('F1 Macro')
    axes[0, 1].set_title('F1 Macro vs Iterations')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Log Loss vs Iteration
    axes[1, 0].plot(df['iteration'], df['trainLogLoss'], 'o-', label='Train', linewidth=2, markersize=8)
    axes[1, 0].plot(df['iteration'], df['valLogLoss'], 's-', label='Validation', linewidth=2, markersize=8)
    axes[1, 0].set_xlabel('Max Iterations')
    axes[1, 0].set_ylabel('Log Loss')
    axes[1, 0].set_title('Log Loss vs Iterations')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Train-Val Gap (Overfitting detection)
    df['accuracy_gap'] = df['trainAccuracy'] - df['valAccuracy']
    df['f1_gap'] = df['trainF1Macro'] - df['valF1Macro']
    df['loss_gap'] = df['valLogLoss'] - df['trainLogLoss']
    
    axes[1, 1].plot(df['iteration'], df['accuracy_gap'], 'o-', label='Accuracy Gap', linewidth=2, markersize=8)
    axes[1, 1].plot(df['iteration'], df['f1_gap'], 's-', label='F1 Gap', linewidth=2, markersize=8)
    axes[1, 1].plot(df['iteration'], df['loss_gap'], '^-', label='Loss Gap', linewidth=2, markersize=8)
    axes[1, 1].set_xlabel('Max Iterations')
    axes[1, 1].set_ylabel('Gap (Train - Val)')
    axes[1, 1].set_title('Overfitting Detection (Train-Val Gap)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def plot_binary_learning_curves(data, save_path):
    """Plot learning curves for binary models."""
    binary_data = data.get('binary', {})
    if not binary_data:
        print("No binary learning curves data")
        return
    
    n_models = len(binary_data)
    fig, axes = plt.subplots(n_models, 3, figsize=(18, 5 * n_models))
    if n_models == 1:
        axes = axes.reshape(1, -1)
    fig.suptitle('Binary Models Learning Curves', fontsize=16, fontweight='bold')
    
    for i, (model_name, curves) in enumerate(binary_data.items()):
        if not curves:
            continue
        df = pd.DataFrame(curves)
        
        # Accuracy
        axes[i, 0].plot(df['iteration'], df['trainAccuracy'], 'o-', label='Train', linewidth=2, markersize=8)
        axes[i, 0].plot(df['iteration'], df['valAccuracy'], 's-', label='Validation', linewidth=2, markersize=8)
        axes[i, 0].set_xlabel('Max Iterations')
        axes[i, 0].set_ylabel('Accuracy')
        axes[i, 0].set_title(f'{model_name} - Accuracy')
        axes[i, 0].legend()
        axes[i, 0].grid(True, alpha=0.3)
        
        # F1 Macro
        axes[i, 1].plot(df['iteration'], df['trainF1Macro'], 'o-', label='Train', linewidth=2, markersize=8)
        axes[i, 1].plot(df['iteration'], df['valF1Macro'], 's-', label='Validation', linewidth=2, markersize=8)
        axes[i, 1].set_xlabel('Max Iterations')
        axes[i, 1].set_ylabel('F1')
        axes[i, 1].set_title(f'{model_name} - F1')
        axes[i, 1].legend()
        axes[i, 1].grid(True, alpha=0.3)
        
        # Log Loss
        axes[i, 2].plot(df['iteration'], df['trainLogLoss'], 'o-', label='Train', linewidth=2, markersize=8)
        axes[i, 2].plot(df['iteration'], df['valLogLoss'], 's-', label='Validation', linewidth=2, markersize=8)
        axes[i, 2].set_xlabel('Max Iterations')
        axes[i, 2].set_ylabel('Log Loss')
        axes[i, 2].set_title(f'{model_name} - Log Loss')
        axes[i, 2].legend()
        axes[i, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def plot_cv_results(cv_json_path, save_path):
    """Plot cross-validation results with mean ± std."""
    with open(cv_json_path, 'r') as f:
        cv_data = json.load(f)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('5-Fold Cross-Validation Results', fontsize=16, fontweight='bold')
    
    # Polarity metrics across folds
    polarity_f1 = [f['polarity']['f1Macro'] for f in cv_data['folds']]
    type_f1 = [f['type']['f1Macro'] for f in cv_data['folds']]
    
    folds = list(range(1, len(polarity_f1) + 1))
    
    axes[0].bar(folds, polarity_f1, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0].axhline(y=np.mean(polarity_f1), color='red', linestyle='--', label=f'Mean: {np.mean(polarity_f1):.4f}')
    axes[0].axhline(y=np.mean(polarity_f1) - np.std(polarity_f1), color='orange', linestyle=':', label=f'±1 Std: {np.std(polarity_f1):.4f}')
    axes[0].axhline(y=np.mean(polarity_f1) + np.std(polarity_f1), color='orange', linestyle=':')
    axes[0].set_xlabel('Fold')
    axes[0].set_ylabel('F1 Macro')
    axes[0].set_title('Polarity F1 Macro per Fold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].bar(folds, type_f1, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[1].axhline(y=np.mean(type_f1), color='red', linestyle='--', label=f'Mean: {np.mean(type_f1):.4f}')
    axes[1].axhline(y=np.mean(type_f1) - np.std(type_f1), color='orange', linestyle=':', label=f'±1 Std: {np.std(type_f1):.4f}')
    axes[1].axhline(y=np.mean(type_f1) + np.std(type_f1), color='orange', linestyle=':')
    axes[1].set_xlabel('Fold')
    axes[1].set_ylabel('F1 Macro')
    axes[1].set_title('Type F1 Macro per Fold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def main():
    print("Generating visualizations...")
    
    # Load learning curves
    lc_path = Path("output/learning_curves.json")
    if lc_path.exists():
        with open(lc_path, 'r') as f:
            lc_data = json.load(f)
        
        plot_fusion_learning_curves(lc_data, 'fusionPolarity', PLOTS_DIR / "learning_curves_polarity.png")
        plot_fusion_learning_curves(lc_data, 'fusionType', PLOTS_DIR / "learning_curves_type.png")
        plot_binary_learning_curves(lc_data, PLOTS_DIR / "learning_curves_binary.png")
    
    # Load CV results
    cv_path = Path("output/cv_results.json")
    if cv_path.exists():
        plot_cv_results(cv_path, PLOTS_DIR / "cv_results.png")
    
    print(f"\nAll visualizations saved to {PLOTS_DIR}/")

if __name__ == "__main__":
    main()