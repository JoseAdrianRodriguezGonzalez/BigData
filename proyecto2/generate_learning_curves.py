#!/usr/bin/env python3
"""
Generate learning curve plots from learning_curves.json.
Run from project root: python generate_learning_curves.py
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
plt.rcParams['font.size'] = 11

OUTPUT_DIR = Path("output")
PLOTS_DIR = Path("plots")
LEARNING_CURVES_DIR = PLOTS_DIR / "learning_curves"
LEARNING_CURVES_DIR.mkdir(exist_ok=True, parents=True)

def load_learning_curves(json_path):
    """Load learning curves from JSON."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def plot_fusion_curves(data, task_name, save_path):
    """Plot fusion model learning curves (F1, Accuracy, Log Loss)."""
    curves = data.get(f'fusion{task_name.capitalize()}', [])
    if not curves:
        print(f"No data for fusion{task_name.capitalize()}")
        return
    
    df = pd.DataFrame(curves)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # F1 Macro
    ax = axes[0, 0]
    ax.plot(df['iteration'], df['trainF1Macro'], 'o-', label='Train', linewidth=2, markersize=8)
    ax.plot(df['iteration'], df['valF1Macro'], 's-', label='Val', linewidth=2, markersize=8)
    ax.set_xlabel('Iterations')
    ax.set_ylabel('F1 Macro')
    ax.set_title(f'{task_name.capitalize()} Fusion - F1 Macro', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    # Accuracy
    ax = axes[0, 1]
    ax.plot(df['iteration'], df['trainAccuracy'], 'o-', label='Train', linewidth=2, markersize=8)
    ax.plot(df['iteration'], df['valAccuracy'], 's-', label='Val', linewidth=2, markersize=8)
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{task_name.capitalize()} Fusion - Accuracy', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    # Log Loss
    ax = axes[1, 0]
    ax.plot(df['iteration'], df['trainLogLoss'], 'o-', label='Train', linewidth=2, markersize=8)
    ax.plot(df['iteration'], df['valLogLoss'], 's-', label='Val', linewidth=2, markersize=8)
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Log Loss')
    ax.set_title(f'{task_name.capitalize()} Fusion - Log Loss', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # F1 Macro zoomed (val only, for clarity)
    ax = axes[1, 1]
    ax.plot(df['iteration'], df['valF1Macro'], 's-', label='Val F1 Macro', linewidth=3, markersize=10, color='green')
    ax.set_xlabel('Iterations')
    ax.set_ylabel('Val F1 Macro')
    ax.set_title(f'{task_name.capitalize()} Fusion - Val F1 Macro (Detail)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    plt.suptitle(f'{task_name.capitalize()} Fusion Learning Curves', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def plot_binary_curves(data, save_path):
    """Plot binary classifier learning curves (faceted grid)."""
    binary_data = data.get('binary', {})
    if not binary_data:
        print("No binary classifier data")
        return
    
    classifiers = list(binary_data.keys())
    n_classifiers = len(classifiers)
    
    # Calculate grid size
    n_cols = min(4, n_classifiers)
    n_rows = (n_classifiers + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    axes = axes.flatten()
    
    for idx, clf_name in enumerate(classifiers):
        curves = binary_data[clf_name]
        df = pd.DataFrame(curves)
        ax = axes[idx]
        
        ax.plot(df['iteration'], df['trainF1Macro'], 'o-', label='Train', linewidth=2, markersize=6)
        ax.plot(df['iteration'], df['valF1Macro'], 's-', label='Val', linewidth=2, markersize=6)
        ax.set_xlabel('Iterations')
        ax.set_ylabel('F1 Macro')
        ax.set_title(clf_name, fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.05)
    
    # Hide unused subplots
    for idx in range(len(classifiers), len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle('Binary Classifier Learning Curves (Val F1 Macro)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def main():
    print("Generating learning curve visualizations...")
    
    json_path = OUTPUT_DIR / "learning_curves.json"
    if not json_path.exists():
        print(f"Error: {json_path} not found!")
        return
    
    data = load_learning_curves(json_path)
    
    # Plot fusion curves for polarity and type
    plot_fusion_curves(data, 'Polarity', LEARNING_CURVES_DIR / "fusion_polarity_curves.png")
    plot_fusion_curves(data, 'Type', LEARNING_CURVES_DIR / "fusion_type_curves.png")
    
    # Plot binary classifier curves
    plot_binary_curves(data, LEARNING_CURVES_DIR / "binary_classifiers_curves.png")
    
    # Summary stats
    print("\n=== LEARNING CURVES SUMMARY ===")
    for task in ['Polarity', 'Type']:
        curves = data.get(f'fusion{task}', [])
        if curves:
            df = pd.DataFrame(curves)
            print(f"\n{task} Fusion:")
            for _, row in df.iterrows():
                print(f"  Iter {int(row['iteration']):3d}: Train F1={row['trainF1Macro']:.4f} Val F1={row['valF1Macro']:.4f} "
                      f"Train Acc={row['trainAccuracy']:.4f} Val Acc={row['valAccuracy']:.4f}")
    
    print(f"\nAll plots saved to {LEARNING_CURVES_DIR}/")

if __name__ == "__main__":
    main()