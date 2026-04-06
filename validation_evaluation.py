#!/usr/bin/env python3
"""
Validation and Evaluation Script for Statistical Anomaly Detection

Runs the detection system on UNSW-NB15 dataset and evaluates performance
by comparing predictions against actual labels.

Calculates:
- Accuracy, Precision, Recall, F1-Score
- False Positive Rate, False Negative Rate
- Confusion Matrix
- Per-attack-type performance
- ROC curve data
"""

import pandas as pd
import numpy as np
from statistical_detection import StatisticalAnomalyDetector
import warnings
warnings.filterwarnings('ignore')


class DetectionValidator:
    """
    Validates statistical detection performance against ground truth labels.
    """

    def __init__(self, detector):
        """
        Initialize validator with a detector instance.

        Args:
            detector: StatisticalAnomalyDetector instance
        """
        self.detector = detector
        self.results_df = None
        self.metrics = {}

    def run_detection_with_labels(self, file_paths):
        """
        Run detection and preserve actual labels for comparison.

        Args:
            file_paths: List of CSV file paths to analyze

        Returns:
            DataFrame with predictions and actual labels
        """
        print("="*70)
        print("STATISTICAL DETECTION VALIDATION")
        print("="*70)

        # Load data
        df = self.detector.load_data(file_paths)

        # Store actual labels before processing
        actual_labels = df['label'].copy()  # 0 = normal, 1 = attack
        actual_attack_cat = df['attack_cat'].copy() if 'attack_cat' in df.columns else None

        # Feature engineering
        df = self.detector.engineer_features(df)

        # Run three detection methods
        df = self.detector.method1_isolation_forest(df)
        df = self.detector.method2_entropy_analysis(df)
        df = self.detector.method3_behavioral_profiling(df)

        # Combine results
        df = self.detector.ensemble_scoring(df)

        # Add actual labels back
        df['actual_label'] = actual_labels
        if actual_attack_cat is not None:
            df['actual_attack_cat'] = actual_attack_cat

        self.results_df = df
        return df

    def calculate_metrics(self, threshold=0.6):
        """
        Calculate performance metrics comparing predictions to actual labels.

        Args:
            threshold: Anomaly score threshold for classification (default 0.6)
        """
        if self.results_df is None:
            raise ValueError("Must run detection first using run_detection_with_labels()")

        print("\n" + "="*70)
        print("PERFORMANCE EVALUATION")
        print("="*70)
        print(f"\nDetection Threshold: {threshold}")

        df = self.results_df

        # Predictions vs Actual
        # Predicted: final_anomaly_score > threshold = suspicious (1)
        # Actual: label column (0 = normal, 1 = attack)
        y_true = df['actual_label'].values
        y_pred = (df['final_anomaly_score'] > threshold).astype(int).values

        # Confusion Matrix
        TP = np.sum((y_pred == 1) & (y_true == 1))  # Correctly identified attacks
        TN = np.sum((y_pred == 0) & (y_true == 0))  # Correctly identified normal
        FP = np.sum((y_pred == 1) & (y_true == 0))  # False alarms (normal flagged as attack)
        FN = np.sum((y_pred == 0) & (y_true == 1))  # Missed attacks (attack flagged as normal)

        total = len(y_true)
        total_attacks = np.sum(y_true == 1)
        total_normal = np.sum(y_true == 0)

        # Core Metrics
        accuracy = (TP + TN) / total if total > 0 else 0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0  # Detection Rate
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # Error Rates
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0  # False Positive Rate
        fnr = FN / (FN + TP) if (FN + TP) > 0 else 0  # False Negative Rate (Missed Detection Rate)

        # Store metrics
        self.metrics = {
            'threshold': threshold,
            'TP': TP,
            'TN': TN,
            'FP': FP,
            'FN': FN,
            'total': total,
            'total_attacks': total_attacks,
            'total_normal': total_normal,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'fpr': fpr,
            'fnr': fnr
        }

        # Print Confusion Matrix
        print("\n--- Confusion Matrix ---")
        print(f"{'':>20} | Predicted Normal | Predicted Attack")
        print(f"{'-'*60}")
        print(f"{'Actual Normal':>20} | {TN:>16,} | {FP:>16,}")
        print(f"{'Actual Attack':>20} | {FN:>16,} | {TP:>16,}")
        print(f"{'-'*60}")
        print(f"{'Total':>20} | {TN+FN:>16,} | {FP+TP:>16,}")

        # Print Key Metrics
        print("\n--- Performance Metrics ---")
        print(f"Total Flows:           {total:>12,}")
        print(f"  - Normal:            {total_normal:>12,} ({total_normal/total*100:.1f}%)")
        print(f"  - Attacks:           {total_attacks:>12,} ({total_attacks/total*100:.1f}%)")
        print()
        print(f"Accuracy:              {accuracy:>12.2%}  (Correct predictions / Total)")
        print(f"Precision:             {precision:>12.2%}  (True attacks / All flagged)")
        print(f"Recall (Detection):    {recall:>12.2%}  (Detected attacks / Total attacks)")
        print(f"F1-Score:              {f1_score:>12.2%}  (Harmonic mean of precision & recall)")
        print()
        print(f"False Positive Rate:   {fpr:>12.2%}  (Normal flagged as attack)")
        print(f"False Negative Rate:   {fnr:>12.2%}  (Attacks missed)")

        # Additional Statistics
        print("\n--- Detection Statistics ---")
        print(f"True Positives:        {TP:>12,}  (Attacks correctly detected)")
        print(f"True Negatives:        {TN:>12,}  (Normal correctly identified)")
        print(f"False Positives:       {FP:>12,}  (False alarms)")
        print(f"False Negatives:       {FN:>12,}  (Missed attacks)")

        return self.metrics

    def analyze_per_attack_type(self, threshold=0.6):
        """
        Analyze detection performance per attack category.
        """
        if self.results_df is None:
            raise ValueError("Must run detection first")

        if 'actual_attack_cat' not in self.results_df.columns:
            print("\n[!] Attack category information not available")
            return

        print("\n" + "="*70)
        print("PER-ATTACK-TYPE ANALYSIS")
        print("="*70)

        df = self.results_df

        # Get attack types (excluding empty string for normal traffic)
        attack_types = df[df['actual_label'] == 1]['actual_attack_cat'].unique()
        attack_types = [at for at in attack_types if pd.notna(at) and at != '']

        print(f"\nFound {len(attack_types)} attack categories\n")

        attack_performance = []

        for attack_type in sorted(attack_types):
            # Filter to this attack type
            attack_mask = (df['actual_attack_cat'] == attack_type)
            attack_flows = df[attack_mask]

            if len(attack_flows) == 0:
                continue

            # Calculate detection rate for this attack type
            detected = (attack_flows['final_anomaly_score'] > threshold).sum()
            total = len(attack_flows)
            detection_rate = detected / total if total > 0 else 0

            # Average anomaly score for this attack type
            avg_score = attack_flows['final_anomaly_score'].mean()

            attack_performance.append({
                'attack_type': attack_type,
                'total_flows': total,
                'detected': detected,
                'missed': total - detected,
                'detection_rate': detection_rate,
                'avg_anomaly_score': avg_score
            })

        # Print table
        print(f"{'Attack Type':<20} | {'Total':<10} | {'Detected':<10} | {'Missed':<10} | {'Rate':<10} | {'Avg Score':<10}")
        print("-" * 85)

        for perf in attack_performance:
            print(f"{perf['attack_type']:<20} | "
                  f"{perf['total_flows']:<10,} | "
                  f"{perf['detected']:<10,} | "
                  f"{perf['missed']:<10,} | "
                  f"{perf['detection_rate']:<10.2%} | "
                  f"{perf['avg_anomaly_score']:<10.3f}")

        return attack_performance

    def analyze_method_contributions(self, threshold=0.6):
        """
        Analyze which detection methods contribute most to true positives.
        """
        if self.results_df is None:
            raise ValueError("Must run detection first")

        print("\n" + "="*70)
        print("DETECTION METHOD CONTRIBUTIONS")
        print("="*70)

        df = self.results_df

        # Filter to actual attacks
        attacks = df[df['actual_label'] == 1].copy()

        # Check which methods detected each attack (score > 0.5)
        attacks['if_detected'] = attacks['if_score'] > 0.5
        attacks['entropy_detected'] = attacks['entropy_anomaly_score'] > 0.5
        attacks['behavioral_detected'] = attacks['behavioral_score'] > 0.5
        attacks['ensemble_detected'] = attacks['final_anomaly_score'] > threshold

        total_attacks = len(attacks)
        detected_attacks = attacks['ensemble_detected'].sum()

        print(f"\nTotal Actual Attacks: {total_attacks:,}")
        print(f"Detected by Ensemble: {detected_attacks:,} ({detected_attacks/total_attacks*100:.1f}%)")
        print()

        # Individual method contributions
        if_detections = attacks['if_detected'].sum()
        entropy_detections = attacks['entropy_detected'].sum()
        behavioral_detections = attacks['behavioral_detected'].sum()

        print("--- Individual Method Detection Rates ---")
        print(f"Isolation Forest:      {if_detections:>10,}  ({if_detections/total_attacks*100:.1f}%)")
        print(f"Entropy Analysis:      {entropy_detections:>10,}  ({entropy_detections/total_attacks*100:.1f}%)")
        print(f"Behavioral Profiling:  {behavioral_detections:>10,}  ({behavioral_detections/total_attacks*100:.1f}%)")

        # Method agreement on true positives
        print("\n--- Method Agreement on Detected Attacks ---")

        detected_only = attacks[attacks['ensemble_detected']]

        if len(detected_only) > 0:
            all_three = (detected_only['if_detected'] &
                        detected_only['entropy_detected'] &
                        detected_only['behavioral_detected']).sum()

            any_two = ((detected_only['if_detected'] & detected_only['entropy_detected']) |
                      (detected_only['if_detected'] & detected_only['behavioral_detected']) |
                      (detected_only['entropy_detected'] & detected_only['behavioral_detected'])).sum()

            only_one = detected_attacks - any_two

            print(f"All 3 methods agreed:  {all_three:>10,}  ({all_three/detected_attacks*100:.1f}%)")
            print(f"Any 2 methods agreed:  {any_two:>10,}  ({any_two/detected_attacks*100:.1f}%)")
            print(f"Only 1 method:         {only_one:>10,}  ({only_one/detected_attacks*100:.1f}%)")

    def threshold_sensitivity_analysis(self, thresholds=None):
        """
        Analyze performance at different threshold values.
        """
        if self.results_df is None:
            raise ValueError("Must run detection first")

        if thresholds is None:
            thresholds = [0.4, 0.5, 0.6, 0.7, 0.8]

        print("\n" + "="*70)
        print("THRESHOLD SENSITIVITY ANALYSIS")
        print("="*70)

        print(f"\n{'Threshold':<12} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'FPR':<10}")
        print("-" * 75)

        results = []

        for threshold in thresholds:
            df = self.results_df
            y_true = df['actual_label'].values
            y_pred = (df['final_anomaly_score'] > threshold).astype(int).values

            TP = np.sum((y_pred == 1) & (y_true == 1))
            TN = np.sum((y_pred == 0) & (y_true == 0))
            FP = np.sum((y_pred == 1) & (y_true == 0))
            FN = np.sum((y_pred == 0) & (y_true == 1))

            total = len(y_true)
            accuracy = (TP + TN) / total
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            fpr = FP / (FP + TN) if (FP + TN) > 0 else 0

            print(f"{threshold:<12.1f} | {accuracy:<10.2%} | {precision:<10.2%} | {recall:<10.2%} | {f1:<10.2%} | {fpr:<10.2%}")

            results.append({
                'threshold': threshold,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'fpr': fpr
            })

        # Find optimal threshold (max F1-score)
        best = max(results, key=lambda x: x['f1_score'])
        print(f"\nOptimal Threshold (max F1): {best['threshold']} (F1={best['f1_score']:.2%})")

        return results

    def generate_summary_report(self):
        """
        Generate a comprehensive summary report.
        """
        print("\n" + "="*70)
        print("VALIDATION SUMMARY")
        print("="*70)

        if not self.metrics:
            print("\n[!] No metrics calculated yet. Run calculate_metrics() first.")
            return

        m = self.metrics

        print(f"\n{self.results_df is not None and len(self.results_df)} flows analyzed")
        print(f"Detection Threshold: {m['threshold']}")

        print("\n--- Overall Performance ---")
        print(f"✓ Accuracy:     {m['accuracy']:.2%}")
        print(f"✓ Precision:    {m['precision']:.2%}")
        print(f"✓ Recall:       {m['recall']:.2%}")
        print(f"✓ F1-Score:     {m['f1_score']:.2%}")

        print("\n--- Error Analysis ---")
        print(f"✗ False Positive Rate: {m['fpr']:.2%} ({m['FP']:,} false alarms)")
        print(f"✗ False Negative Rate: {m['fnr']:.2%} ({m['FN']:,} missed attacks)")

        print("\n--- Interpretation ---")

        # Precision interpretation
        if m['precision'] >= 0.8:
            print(f"• HIGH PRECISION: {m['precision']:.0%} of flagged flows are actual attacks (low false alarms)")
        elif m['precision'] >= 0.6:
            print(f"• MODERATE PRECISION: {m['precision']:.0%} of flagged flows are actual attacks")
        else:
            print(f"• LOW PRECISION: Only {m['precision']:.0%} of flagged flows are actual attacks (many false alarms)")

        # Recall interpretation
        if m['recall'] >= 0.8:
            print(f"• HIGH RECALL: Detects {m['recall']:.0%} of all attacks (few missed)")
        elif m['recall'] >= 0.6:
            print(f"• MODERATE RECALL: Detects {m['recall']:.0%} of all attacks")
        else:
            print(f"• LOW RECALL: Only detects {m['recall']:.0%} of all attacks (many missed)")

        # Overall assessment
        if m['f1_score'] >= 0.75:
            print(f"\n✓ STRONG PERFORMANCE: F1-Score of {m['f1_score']:.2%} indicates good balance")
        elif m['f1_score'] >= 0.60:
            print(f"\n⚠ ACCEPTABLE PERFORMANCE: F1-Score of {m['f1_score']:.2%}")
        else:
            print(f"\n✗ WEAK PERFORMANCE: F1-Score of {m['f1_score']:.2%} needs improvement")


def main():
    """Main execution function."""
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # File paths
    file_paths = [
        os.path.join(base_dir, 'data', 'UNSW-NB15_1.csv'),
        os.path.join(base_dir, 'data', 'UNSW-NB15_2.csv')
    ]

    # Initialize detector with optimized thresholds
    detector = StatisticalAnomalyDetector(
        contamination=0.03,       # Slightly above attack rate for better recall
        entropy_threshold=2.0,    # Unused (kept for compatibility)
        zscore_threshold=2.5      # Reduced from 3.0 for better sensitivity
    )

    # Initialize validator
    validator = DetectionValidator(detector)

    # Run detection with labels
    results_df = validator.run_detection_with_labels(file_paths)

    # Calculate performance metrics (using optimized threshold)
    validator.calculate_metrics(threshold=0.5)

    # Analyze per-attack-type performance
    validator.analyze_per_attack_type(threshold=0.5)

    # Analyze method contributions
    validator.analyze_method_contributions(threshold=0.5)

    # Threshold sensitivity analysis
    validator.threshold_sensitivity_analysis(thresholds=[0.4, 0.45, 0.5, 0.55, 0.6])

    # Generate summary
    validator.generate_summary_report()

    # Save detailed results
    output_file = os.path.join(base_dir, 'data', 'validation_results.csv')
    result_cols = [
        'srcip', 'sport', 'dstip', 'dsport', 'proto', 'service',
        'if_score', 'entropy_anomaly_score', 'behavioral_score',
        'ensemble_score', 'final_anomaly_score', 'is_suspicious',
        'actual_label', 'actual_attack_cat'
    ]

    available_cols = [col for col in result_cols if col in results_df.columns]
    results_df[available_cols].to_csv(output_file, index=False)
    print(f"\n[*] Detailed results saved to: {output_file}")

    print("\n" + "="*70)
    print("VALIDATION COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
