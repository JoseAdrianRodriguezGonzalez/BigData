#!/usr/bin/env python3
"""
Generate confusion matrix heatmaps and class distribution plots from pipeline outputs.
Run from project root: python generate_plots.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 10)
plt.rcParams['font.size'] = 11

OUTPUT_DIR = Path("output")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

def load_confusion_matrix(csv_path):
    """Load confusion matrix from CSV."""
    df = pd.read_csv(csv_path)
    return df

def plot_confusion_matrix(df, task_name, split, save_path):
    """Plot confusion matrix as heatmap with counts and percentages."""
    # Pivot to matrix form - aggregate duplicates by summing counts
    matrix = df.groupby(['label', 'prediction'])['count'].sum().unstack(fill_value=0)
    
    # Ensure proper ordering
    if task_name == 'polarity':
        labels = [0, 1, 2, 3, 4]
        label_names = ['★ (1)', '★★ (2)', '★★★ (3)', '★★★★ (4)', '★★★★★ (5)']
    else:  # type
        labels = [0, 1, 2]
        label_names = ['Attractive', 'Hotel', 'Restaurant']
    
    matrix = matrix.reindex(index=labels, columns=labels, fill_value=0)
    
    # Calculate percentages per row (recall)
    matrix_pct = matrix.div(matrix.sum(axis=1), axis=0) * 100
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Absolute counts
    sns.heatmap(matrix, annot=True, fmt='.0f', cmap='Blues', 
                xticklabels=label_names, yticklabels=label_names,
                cbar_kws={'label': 'Count'}, ax=ax1)
    ax1.set_title(f'{task_name.capitalize()} Confusion Matrix - {split} (Counts)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Predicted Label', fontsize=12)
    ax1.set_ylabel('True Label', fontsize=12)
    
    # Percentages (recall per class)
    sns.heatmap(matrix_pct, annot=True, fmt='.1f', cmap='RdYlGn', 
                xticklabels=label_names, yticklabels=label_names,
                cbar_kws={'label': 'Recall %'}, ax=ax2, vmin=0, vmax=100)
    ax2.set_title(f'{task_name.capitalize()} Confusion Matrix - {split} (Recall %)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Predicted Label', fontsize=12)
    ax2.set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def plot_class_distribution(df, task_name, split, save_path):
    """Plot class distribution from confusion matrix."""
    # Sum by true label
    class_counts = df.groupby('label')['count'].sum().sort_index()
    
    if task_name == 'polarity':
        label_names = ['★ (1)', '★★ (2)', '★★★ (3)', '★★★★ (4)', '★★★★★ (5)']
    else:
        label_names = ['Attractive', 'Hotel', 'Restaurant']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(class_counts)), class_counts.values, color='steelblue', edgecolor='black')
    ax.set_xticks(range(len(class_counts)))
    ax.set_xticklabels(label_names)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title(f'{task_name.capitalize()} Class Distribution - {split}', fontsize=14, fontweight='bold')
    
    # Add count labels on bars
    for bar, count in zip(bars, class_counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(class_counts)*0.01,
                f'{int(count):,}', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

def plot_metrics_comparison(save_path):
    """Plot train/val/test metrics comparison if available."""
    # This would need metrics CSVs - skip for now
    pass

def main():
    print("Generating visualizations...")
    
    # Process Polarity
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"polarity_confusion_{split}.csv"
        if csv_path.exists():
            df = load_confusion_matrix(csv_path)
            plot_confusion_matrix(df, 'polarity', split.capitalize(), PLOTS_DIR / f"polarity_confusion_{split}.png")
            plot_class_distribution(df, 'polarity', split.capitalize(), PLOTS_DIR / f"polarity_distribution_{split}.png")
    
    # Combined polarity
    csv_path = OUTPUT_DIR / "polarity_confusion.csv"
    if csv_path.exists():
        df = load_confusion_matrix(csv_path)
        plot_confusion_matrix(df, 'polarity', 'Combined', PLOTS_DIR / "polarity_confusion_combined.png")
    
    # Process Type
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"type_confusion_{split}.csv"
        if csv_path.exists():
            df = load_confusion_matrix(csv_path)
            plot_confusion_matrix(df, 'type', split.capitalize(), PLOTS_DIR / f"type_confusion_{split}.png")
            plot_class_distribution(df, 'type', split.capitalize(), PLOTS_DIR / f"type_distribution_{split}.png")
    
    # Combined type
    csv_path = OUTPUT_DIR / "type_confusion.csv"
    if csv_path.exists():
        df = load_confusion_matrix(csv_path)
        plot_confusion_matrix(df, 'type', 'Combined', PLOTS_DIR / "type_confusion_combined.png")
    
    # Print summary stats
    print("\n=== POLARITY SUMMARY ===")
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"polarity_confusion_{split}.csv"
        if csv_path.exists():
            df = load_confusion_matrix(csv_path)
            for label in sorted(df['label'].unique()):
                row = df[df['label']==label]
                total = row['count'].sum()
                correct = row[row['label']==row['prediction']]['count'].sum()
                recall = correct / total * 100 if total > 0 else 0
                print(f"  {split.capitalize()} Class {label}: {total:,} samples, Recall: {recall:.1f}%")
    
    print("\n=== TYPE SUMMARY ===")
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"type_confusion_{split}.csv"
        if csv_path.exists():
            df = load_confusion_matrix(csv_path)
            label_names = {0: 'Attractive', 1: 'Hotel', 2: 'Restaurant'}
            for label in sorted(df['label'].unique()):
                row = df[df['label']==label]
                total = row['count'].sum()
                correct = row[row['label']==row['prediction']]['count'].sum()
                recall = correct / total * 100 if total > 0 else 0
                print(f"  {split.capitalize()} {label_names[label]}: {total:,} samples, Recall: {recall:.1f}%")
    
    print(f"\nAll plots saved to {PLOTS_DIR}/")

if __name__ == "__main__":
    main()