#!/usr/bin/env python3
"""
Test UNSW-NB15 Trained Model on CICIDS Dataset

This script tests how well a model trained on UNSW-NB15 generalizes to
the CICIDS dataset (Monday/Tuesday working hours).

Note: Significant performance degradation is expected due to feature mismatch.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_score,
    recall_score, f1_score, accuracy_score, roc_auc_score
)
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

from cicids_data_mapper import load_and_transform


def load_model(model_path):
    """Load the trained model from pickle file."""
    print("=" * 70)
    print("MODEL LOADING")
    print("=" * 70)

    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)

    print(f"[*] Model loaded from: {model_path}")
    print(f"[*] Model type: {model_data['model_name']}")
    print(f"[*] Expected features: {len(model_data['feature_columns'])}")

    return model_data


def evaluate_model(y_true, y_pred, y_prob=None):
    """Calculate evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0)
    }

    if y_prob is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics['roc_auc'] = None

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        metrics['TN'] = cm[0, 0]
        metrics['FP'] = cm[0, 1]
        metrics['FN'] = cm[1, 0]
        metrics['TP'] = cm[1, 1]
    else:
        metrics['TN'] = metrics['FP'] = metrics['FN'] = metrics['TP'] = 0

    return metrics


def per_attack_analysis(y_true, y_pred, original_labels):
    """Analyze detection rates per attack type."""
    print("\n" + "=" * 70)
    print("PER-ATTACK TYPE ANALYSIS")
    print("=" * 70)

    # Create DataFrame for analysis
    analysis_df = pd.DataFrame({
        'original_label': original_labels,
        'true_binary': y_true,
        'predicted': y_pred
    })

    # Get unique attack types
    attack_types = analysis_df['original_label'].unique()

    print(f"\n{'Attack Type':<20} {'Count':>10} {'Detected':>10} {'Rate':>10}")
    print("-" * 52)

    for attack in sorted(attack_types):
        mask = analysis_df['original_label'] == attack
        count = mask.sum()
        true_label = 0 if attack == 'BENIGN' else 1

        if true_label == 0:
            # For BENIGN, "detected correctly" means predicted as 0
            detected = (analysis_df.loc[mask, 'predicted'] == 0).sum()
            rate = detected / count * 100 if count > 0 else 0
            print(f"{attack:<20} {count:>10,} {detected:>10,} {rate:>9.2f}%  (True Negative Rate)")
        else:
            # For attacks, "detected" means predicted as 1
            detected = (analysis_df.loc[mask, 'predicted'] == 1).sum()
            rate = detected / count * 100 if count > 0 else 0
            print(f"{attack:<20} {count:>10,} {detected:>10,} {rate:>9.2f}%  (Detection Rate)")


def main():
    """Main execution function."""
    start_time = datetime.now()

    print("\n" + "=" * 70)
    print("CROSS-DATASET MODEL EVALUATION")
    print("Testing UNSW-NB15 Model on CICIDS Dataset")
    print("=" * 70)
    print("\n[!] WARNING: Feature mismatch between datasets.")
    print("[!] Many UNSW-NB15 features cannot be mapped from CICIDS.")
    print("[!] Expect significant performance degradation.\n")

    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # File paths
    cicids_files = [
        os.path.join(base_dir, 'data', 'Monday-WorkingHours.pcap_ISCX.csv'),
        os.path.join(base_dir, 'data', 'Tuesday-WorkingHours.pcap_ISCX.csv')
    ]
    model_path = os.path.join(base_dir, 'data', 'best_attack_detector.pkl')

    # Load model
    model_data = load_model(model_path)
    model = model_data['model']
    scaler = model_data['scaler']
    feature_columns = model_data['feature_columns']

    # Load and transform CICIDS data
    X_df, y_true, original_labels = load_and_transform(cicids_files)

    # Ensure feature order matches
    X = X_df[feature_columns].values

    # Apply scaler
    print("\n[*] Applying scaler from trained model...")
    X_scaled = scaler.transform(X)

    # Make predictions
    print("[*] Running predictions...")
    y_pred = model.predict(X_scaled)

    # Get probabilities if available
    y_prob = None
    if hasattr(model, 'predict_proba'):
        y_prob = model.predict_proba(X_scaled)[:, 1]

    # Evaluate
    metrics = evaluate_model(y_true, y_pred, y_prob)

    # Print results
    print("\n" + "=" * 70)
    print("OVERALL RESULTS")
    print("=" * 70)

    print(f"\n{'Metric':<15} {'Value':>12}")
    print("-" * 28)
    print(f"{'Precision':<15} {metrics['precision']:>12.4f}")
    print(f"{'Recall':<15} {metrics['recall']:>12.4f}")
    print(f"{'F1-Score':<15} {metrics['f1']:>12.4f}")
    print(f"{'Accuracy':<15} {metrics['accuracy']:>12.4f}")
    if metrics.get('roc_auc'):
        print(f"{'ROC-AUC':<15} {metrics['roc_auc']:>12.4f}")

    # Confusion Matrix
    print("\n" + "-" * 40)
    print("Confusion Matrix:")
    print(f"{'':>20} | Predicted Normal | Predicted Attack")
    print("-" * 60)
    print(f"{'Actual Normal':>20} | {metrics['TN']:>16,} | {metrics['FP']:>16,}")
    print(f"{'Actual Attack':>20} | {metrics['FN']:>16,} | {metrics['TP']:>16,}")

    # Additional metrics
    total = metrics['TN'] + metrics['FP'] + metrics['FN'] + metrics['TP']
    print(f"\n[*] Total samples tested: {total:,}")
    print(f"[*] False Positive Rate: {metrics['FP']/(metrics['TN']+metrics['FP'])*100:.2f}%")
    if (metrics['TP'] + metrics['FN']) > 0:
        print(f"[*] False Negative Rate: {metrics['FN']/(metrics['TP']+metrics['FN'])*100:.2f}%")

    # Classification report
    print("\n" + "-" * 40)
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Attack']))

    # Per-attack analysis
    per_attack_analysis(y_true, y_pred, original_labels)

    # Timing
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"Total execution time: {duration:.1f} seconds")

    # Summary interpretation
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("""
This evaluation tests cross-dataset generalization: a model trained on
UNSW-NB15 applied to CICIDS data. Key considerations:

1. Feature Mismatch: ~60% of UNSW-NB15 features have no CICIDS equivalent
2. Different Attack Types: UNSW-NB15 attacks differ from CICIDS attacks
3. Different Collection Methods: Different testbeds and capture tools

High false positive/negative rates are expected. This test measures how
well network flow patterns generalize across different datasets, not
the model's inherent quality.
""")


if __name__ == "__main__":
    main()
