#!/usr/bin/env python3
"""
Generate complete metrics CSV from pipeline outputs.
"""

import pandas as pd
import os
from pathlib import Path

OUTPUT_DIR = Path("output")

def extract_metrics_from_confusion(df):
    """Calculate metrics from confusion matrix."""
    # Overall accuracy
    total = df['count'].sum()
    correct = df[df['label'] == df['prediction']]['count'].sum()
    accuracy = correct / total if total > 0 else 0
    
    # Per-class metrics
    classes = sorted(df['label'].unique())
    f1_scores = []
    precisions = []
    recalls = []
    supports = []
    
    for cls in classes:
        tp = df[(df['label'] == cls) & (df['prediction'] == cls)]['count'].sum()
        fp = df[(df['label'] != cls) & (df['prediction'] == cls)]['count'].sum()
        fn = df[(df['label'] == cls) & (df['prediction'] != cls)]['count'].sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        support = df[df['label'] == cls]['count'].sum()
        
        f1_scores.append(f1)
        precisions.append(precision)
        recalls.append(recall)
        supports.append(support)
    
    # Macro averages
    f1_macro = sum(f1_scores) / len(f1_scores) if f1_scores else 0
    precision_macro = sum(precisions) / len(precisions) if precisions else 0
    recall_macro = sum(recalls) / len(recalls) if recalls else 0
    
    # Weighted averages
    total_support = sum(supports)
    f1_weighted = sum(f * s for f, s in zip(f1_scores, supports)) / total_support if total_support > 0 else 0
    precision_weighted = sum(p * s for p, s in zip(precisions, supports)) / total_support if total_support > 0 else 0
    recall_weighted = sum(r * s for r, s in zip(recalls, supports)) / total_support if total_support > 0 else 0
    
    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_weighted': f1_weighted,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'per_class': {
            'class': classes,
            'f1': f1_scores,
            'precision': precisions,
            'recall': recalls,
            'support': supports
        }
    }

def main():
    print("Generating complete metrics CSV...")
    
    all_metrics = []
    
    # Process Polarity
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"polarity_confusion_{split}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            metrics = extract_metrics_from_confusion(df)
            all_metrics.append({
                'task': 'polarity',
                'split': split,
                'accuracy': metrics['accuracy'],
                'f1_macro': metrics['f1_macro'],
                'f1_weighted': metrics['f1_weighted'],
                'precision_macro': metrics['precision_macro'],
                'recall_macro': metrics['recall_macro'],
                'precision_weighted': metrics['precision_weighted'],
                'recall_weighted': metrics['recall_weighted']
            })
            
            # Per-class metrics
            for i, cls in enumerate(metrics['per_class']['class']):
                all_metrics.append({
                    'task': 'polarity',
                    'split': split,
                    'class': cls,
                    'class_name': ['★ (1)', '★★ (2)', '★★★ (3)', '★★★★ (4)', '★★★★★ (5)'][int(cls)],
                    'f1': metrics['per_class']['f1'][i],
                    'precision': metrics['per_class']['precision'][i],
                    'recall': metrics['per_class']['recall'][i],
                    'support': metrics['per_class']['support'][i],
                    'is_macro': False
                })
    
    # Process Type
    label_names = {0: 'Attractive', 1: 'Hotel', 2: 'Restaurant'}
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"type_confusion_{split}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            metrics = extract_metrics_from_confusion(df)
            all_metrics.append({
                'task': 'type',
                'split': split,
                'accuracy': metrics['accuracy'],
                'f1_macro': metrics['f1_macro'],
                'f1_weighted': metrics['f1_weighted'],
                'precision_macro': metrics['precision_macro'],
                'recall_macro': metrics['recall_macro'],
                'precision_weighted': metrics['precision_weighted'],
                'recall_weighted': metrics['recall_weighted']
            })
            
            # Per-class metrics
            for i, cls in enumerate(metrics['per_class']['class']):
                all_metrics.append({
                    'task': 'type',
                    'split': split,
                    'class': cls,
                    'class_name': label_names[int(cls)],
                    'f1': metrics['per_class']['f1'][i],
                    'precision': metrics['per_class']['precision'][i],
                    'recall': metrics['per_class']['recall'][i],
                    'support': metrics['per_class']['support'][i],
                    'is_macro': False
                })
    
    # Add macro rows for type
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"type_confusion_{split}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            metrics = extract_metrics_from_confusion(df)
            all_metrics.append({
                'task': 'type',
                'split': split,
                'accuracy': metrics['accuracy'],
                'f1_macro': metrics['f1_macro'],
                'f1_weighted': metrics['f1_weighted'],
                'precision_macro': metrics['precision_macro'],
                'recall_macro': metrics['recall_macro'],
                'precision_weighted': metrics['precision_weighted'],
                'recall_weighted': metrics['recall_weighted'],
                'is_macro': True
            })
    
    # Add macro rows for polarity
    for split in ['train', 'val', 'test']:
        csv_path = OUTPUT_DIR / f"polarity_confusion_{split}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            metrics = extract_metrics_from_confusion(df)
            all_metrics.append({
                'task': 'polarity',
                'split': split,
                'accuracy': metrics['accuracy'],
                'f1_macro': metrics['f1_macro'],
                'f1_weighted': metrics['f1_weighted'],
                'precision_macro': metrics['precision_macro'],
                'recall_macro': metrics['recall_macro'],
                'precision_weighted': metrics['precision_weighted'],
                'recall_weighted': metrics['recall_weighted'],
                'is_macro': True
            })
    
    # Create DataFrame and save
    df_metrics = pd.DataFrame(all_metrics)
    
    # Reorder columns
    cols = ['task', 'split', 'class', 'class_name', 'is_macro', 
            'accuracy', 'f1_macro', 'f1_weighted', 'precision_macro', 'recall_macro',
            'precision_weighted', 'recall_weighted', 'f1', 'precision', 'recall', 'support']
    df_metrics = df_metrics.reindex(columns=cols)
    
    # Save
    output_path = OUTPUT_DIR / "complete_metrics.csv"
    df_metrics.to_csv(output_path, index=False, float_format='%.6f')
    print(f"Saved complete metrics to {output_path}")
    print(f"Total rows: {len(df_metrics)}")
    
    # Print summary
    print("\n=== MACRO METRICS SUMMARY ===")
    macro_df = df_metrics[df_metrics['is_macro'] == True]
    for _, row in macro_df.iterrows():
        print(f"  {row['task']} {row['split']}: Acc={row['accuracy']:.4f}, F1_macro={row['f1_macro']:.4f}, F1_weighted={row['f1_weighted']:.4f}")

if __name__ == "__main__":
    main()