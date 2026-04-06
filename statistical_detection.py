#!/usr/bin/env python3
"""
Statistical Network Traffic Anomaly Detection System
Implements three unsupervised methods:
1. Isolation Forest - Multi-dimensional outlier detection
2. Entropy Analysis - Detect scanning/DDoS patterns
3. Behavioral Profiling - Service-specific statistical baselines
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class StatisticalAnomalyDetector:
    """
    Multi-method statistical anomaly detector for network traffic.
    Uses unsupervised learning to identify suspicious patterns.
    """

    def __init__(self, contamination=0.1, entropy_threshold=2.0, zscore_threshold=3.0):
        """
        Initialize detector with configurable thresholds.

        Args:
            contamination: Expected proportion of anomalies (0.0-0.5) for Isolation Forest
            entropy_threshold: Minimum entropy threshold (lower = more suspicious)
            zscore_threshold: Standard deviations from mean for behavioral profiling
        """
        self.contamination = contamination
        self.entropy_threshold = entropy_threshold
        self.zscore_threshold = zscore_threshold
        self.isolation_forest = None
        self.scaler = StandardScaler()
        self.service_profiles = {}

    def load_data(self, file_paths):
        """Load and combine multiple CSV files."""
        print(f"[*] Loading data from {len(file_paths)} file(s)...")
        dfs = []
        for path in file_paths:
            df = pd.read_csv(path)
            dfs.append(df)
            print(f"    Loaded {len(df)} records from {path.split('/')[-1]}")

        combined_df = pd.concat(dfs, ignore_index=True)
        print(f"[*] Total records: {len(combined_df)}")
        return combined_df

    def engineer_features(self, df):
        """
        Create derived features for detection.
        Calculates rates, ratios, and flow characteristics.
        """
        print("[*] Engineering features...")

        # Make a copy to avoid modifying original
        df = df.copy()

        # Time-based features
        df['dur'] = df['dur'].replace(0, 0.001)  # Avoid division by zero

        # Traffic rate features
        df['bytes_per_sec'] = (df['sbytes'] + df['dbytes']) / df['dur']
        df['packets_per_sec'] = (df['Spkts'] + df['Dpkts']) / df['dur']
        df['src_bytes_per_sec'] = df['sbytes'] / df['dur']
        df['dst_bytes_per_sec'] = df['dbytes'] / df['dur']

        # Packet size analysis
        df['avg_packet_size'] = (df['sbytes'] + df['dbytes']) / (df['Spkts'] + df['Dpkts'] + 1)
        df['src_avg_packet_size'] = df['sbytes'] / (df['Spkts'] + 1)
        df['dst_avg_packet_size'] = df['dbytes'] / (df['Dpkts'] + 1)

        # Ratio features (asymmetry detection)
        total_bytes = df['sbytes'] + df['dbytes'] + 1
        df['src_byte_ratio'] = df['sbytes'] / total_bytes
        df['dst_byte_ratio'] = df['dbytes'] / total_bytes

        total_packets = df['Spkts'] + df['Dpkts'] + 1
        df['src_packet_ratio'] = df['Spkts'] / total_packets

        # Connection pattern features
        df['jitter_ratio'] = df['Sjit'] / (df['Djit'] + 1)
        df['loss_rate'] = (df['sloss'] + df['dloss']) / total_packets

        # Replace infinite values with NaN, then fill with 0
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)

        print(f"    Created {len(df.columns)} total features")
        return df

    def method1_isolation_forest(self, df):
        """
        Method 1: Isolation Forest Multi-Dimensional Anomaly Detection

        Uses ensemble of isolation trees to identify anomalies in high-dimensional space.
        Effective for detecting outliers without knowing attack patterns.
        """
        print("\n[1] Running Isolation Forest Detection...")

        # Select key features for isolation forest
        feature_cols = [
            'dur', 'sbytes', 'dbytes', 'Spkts', 'Dpkts',
            'Sload', 'Dload', 'bytes_per_sec', 'packets_per_sec',
            'avg_packet_size', 'src_byte_ratio', 'dst_byte_ratio',
            'Sjit', 'Djit', 'loss_rate', 'tcprtt', 'synack', 'ackdat',
            'ct_state_ttl', 'ct_srv_src', 'ct_srv_dst'
        ]

        # Filter to available columns
        available_features = [col for col in feature_cols if col in df.columns]
        X = df[available_features].copy()

        # Handle any remaining NaN or inf values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(0)

        print(f"    Using {len(available_features)} features")
        print(f"    Contamination rate: {self.contamination}")

        # Standardize features
        X_scaled = self.scaler.fit_transform(X)

        # Train Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            n_estimators=100,
            max_samples='auto',
            random_state=42,
            n_jobs=-1
        )

        # Predict anomalies (-1 = anomaly, 1 = normal)
        predictions = self.isolation_forest.fit_predict(X_scaled)

        # Get anomaly scores (lower = more anomalous)
        scores = self.isolation_forest.score_samples(X_scaled)

        # Normalize scores to 0-1 range (higher = more anomalous)
        anomaly_scores = 1 - (scores - scores.min()) / (scores.max() - scores.min())

        df['if_prediction'] = predictions
        df['if_score'] = anomaly_scores

        anomaly_count = (predictions == -1).sum()
        anomaly_pct = (anomaly_count / len(df)) * 100

        print(f"    Detected {anomaly_count} anomalies ({anomaly_pct:.2f}%)")
        print(f"    Score range: [{anomaly_scores.min():.3f}, {anomaly_scores.max():.3f}]")

        return df

    def method2_entropy_analysis(self, df):
        """
        Method 2: Flow-Level Anomaly Detection

        Uses per-flow indicators and dataset's built-in attack features.
        Designed to complement Isolation Forest by catching patterns IF misses.
        """
        print("\n[2] Running Flow-Level Anomaly Detection...")

        # Initialize anomaly score
        df['entropy_anomaly_score'] = 0.0

        total_pkts = df['Spkts'] + df['Dpkts'] + 1
        total_bytes = df['sbytes'] + df['dbytes'] + 1

        # === INDICATOR 1: Connection State Anomalies ===
        suspicious_states = ['INT', 'REQ', 'RST', 'no']
        state_score = df['state'].isin(suspicious_states).astype(float) * 0.6

        # === INDICATOR 2: Small Packet Size (Scanning/Probing) ===
        df['avg_pkt_size'] = total_bytes / (df['Spkts'] + df['Dpkts'] + 1)
        small_pkt_score = np.where(
            df['avg_pkt_size'] < 80,
            (80 - df['avg_pkt_size']) / 80,
            0
        ) * 0.5

        # === INDICATOR 3: Packet Loss ===
        loss_rate = (df['sloss'] + df['dloss']) / (total_pkts + 1)
        loss_score = np.where(loss_rate > 0.1, np.minimum(loss_rate * 1.5, 1.0), 0) * 0.6

        # === INDICATOR 4: High Connection Count to Same Service (Scanning) ===
        ct_srv_score = np.where(
            df['ct_srv_src'] > 10,
            np.minimum((df['ct_srv_src'] - 10) / 40, 1.0),
            0
        ) * 0.5

        # === INDICATOR 5: Time-Window Burst Activity ===
        ct_ltm_score = np.where(
            df['ct_src_ltm'] > 20,
            np.minimum((df['ct_src_ltm'] - 20) / 80, 1.0),
            0
        ) * 0.5

        # === INDICATOR 6: Same Source/Dest IP-Port (Loopback Attack) ===
        same_ip_port_score = df['is_sm_ips_ports'].astype(float) * 0.8

        # === INDICATOR 7: FTP Login Attempts (Brute Force) ===
        ftp_login_score = df['is_ftp_login'].astype(float) * 0.7

        # === INDICATOR 8: Extreme Traffic Asymmetry ===
        asymmetry = np.abs(df['sbytes'] - df['dbytes']) / total_bytes
        asymmetry_score = np.where(asymmetry > 0.9, (asymmetry - 0.9) / 0.1, 0) * 0.4

        # === COMBINE INDICATORS ===
        indicator_scores = np.stack([
            state_score,
            small_pkt_score,
            loss_score,
            ct_srv_score,
            ct_ltm_score,
            same_ip_port_score,
            ftp_login_score,
            asymmetry_score
        ], axis=1)

        # Sum of scores with diminishing returns
        total_score = np.sum(indicator_scores, axis=1)
        indicators_fired = (indicator_scores > 0.2).sum(axis=1)

        # Score based on total evidence, scaled by number of indicators
        df['entropy_anomaly_score'] = np.where(
            indicators_fired >= 2,
            np.minimum(total_score * 0.6, 1.0),  # Multiple indicators
            np.where(
                indicators_fired == 1,
                np.minimum(total_score * 0.4, 0.6),  # Single indicator
                0.0
            )
        )

        # Clean up
        df = df.drop(columns=['avg_pkt_size'], errors='ignore')

        # Statistics
        high_score_count = (df['entropy_anomaly_score'] > 0.3).sum()
        high_score_pct = (high_score_count / len(df)) * 100
        suspicious_count = (df['entropy_anomaly_score'] > 0.5).sum()
        suspicious_pct = (suspicious_count / len(df)) * 100

        print(f"    High anomaly scores (>0.3): {high_score_count} ({high_score_pct:.2f}%)")
        print(f"    Very suspicious (>0.5): {suspicious_count} ({suspicious_pct:.2f}%)")
        print(f"    Score range: [{df['entropy_anomaly_score'].min():.3f}, {df['entropy_anomaly_score'].max():.3f}]")

        return df

    def _calculate_entropy(self, series):
        """Calculate Shannon entropy of a series."""
        value_counts = series.value_counts()
        probabilities = value_counts / len(series)
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        return entropy

    def method3_behavioral_profiling(self, df):
        """
        Method 3: Behavioral Profiling with Statistical Baselines

        Builds statistical profiles (mean, std, percentiles) per service/protocol.
        Flags flows that deviate significantly from normal behavior patterns.
        VECTORIZED for performance.
        """
        print("\n[3] Running Behavioral Profiling...")

        # Create service-protocol combinations for profiling
        # Convert to string to handle mixed types (proto may be numeric)
        df['service_proto'] = df['service'].fillna('unknown').astype(str) + '_' + df['proto'].fillna('unknown').astype(str)

        print("    Building statistical profiles per service-protocol (vectorized)...")

        # Calculate profiles using groupby aggregation (much faster than looping)
        profile_metrics = ['bytes_per_sec', 'packets_per_sec', 'avg_packet_size', 'dur']

        # Calculate mean and std for each service_proto group
        profile_stats = df.groupby('service_proto')[profile_metrics].agg(['mean', 'std', 'count'])

        # Filter out groups with too few samples
        profile_stats = profile_stats[profile_stats[profile_metrics[0]]['count'] >= 10]

        # Store profiles for later reference
        for service_proto in profile_stats.index:
            self.service_profiles[service_proto] = {
                f'{metric}_mean': profile_stats.loc[service_proto, (metric, 'mean')]
                for metric in profile_metrics
            } | {
                f'{metric}_std': profile_stats.loc[service_proto, (metric, 'std')]
                for metric in profile_metrics
            }

        print(f"    Created profiles for {len(self.service_profiles)} service-protocol combinations")

        print("    Calculating z-scores (vectorized)...")

        # Flatten multi-level columns for easier merging
        profile_stats.columns = ['_'.join(col).strip() for col in profile_stats.columns.values]

        # Merge profiles with original dataframe
        df = df.merge(profile_stats, left_on='service_proto', right_index=True, how='left')

        # Calculate z-scores vectorized for each metric
        z_scores_list = []

        for metric in profile_metrics:
            mean_col = f'{metric}_mean'
            std_col = f'{metric}_std'

            # Calculate z-score: |value - mean| / std
            # Handle cases where std is 0 or NaN
            z_score = np.where(
                df[std_col] > 0,
                np.abs(df[metric] - df[mean_col]) / df[std_col],
                0
            )
            # Cap at 10 to prevent extreme outliers from dominating
            z_score = np.minimum(z_score, 10)
            z_scores_list.append(z_score)

        # Calculate average z-score across all metrics
        z_scores_array = np.stack(z_scores_list, axis=1)
        avg_z_scores = np.nanmean(z_scores_array, axis=1)

        # Convert to anomaly score (0-1 range)
        df['behavioral_score'] = np.minimum(avg_z_scores / self.zscore_threshold, 1.0)

        # Handle flows without profiles (assign neutral score)
        df['behavioral_score'] = df['behavioral_score'].fillna(0.5)

        # Clean up temporary columns
        temp_cols = [col for col in df.columns if '_mean' in col or '_std' in col or '_count' in col]
        df = df.drop(columns=temp_cols)

        high_deviation_count = (df['behavioral_score'] > 0.5).sum()
        high_deviation_pct = (high_deviation_count / len(df)) * 100

        print(f"    High deviation flows: {high_deviation_count} ({high_deviation_pct:.2f}%)")
        print(f"    Behavioral score range: [{df['behavioral_score'].min():.3f}, {df['behavioral_score'].max():.3f}]")

        return df

    def ensemble_scoring(self, df):
        """
        Combine scores from all three methods into final anomaly score.
        IF-primary approach with multi-method confirmation.
        """
        print("\n[*] Calculating ensemble anomaly scores...")

        # Calculate method agreement (how many methods flagged this flow)
        if_flagged = df['if_score'] > 0.5
        m2_flagged = df['entropy_anomaly_score'] > 0.3
        m3_flagged = df['behavioral_score'] > 0.5

        df['method_agreement'] = if_flagged.astype(int) + m2_flagged.astype(int) + m3_flagged.astype(int)

        # Base score from IF (our best performer)
        df['ensemble_score'] = df['if_score'].copy()

        # Final score: boost when multiple methods agree, reduce when only one method
        df['final_anomaly_score'] = np.where(
            df['method_agreement'] >= 3,
            np.minimum(df['if_score'] * 1.15, 1.0),  # All 3 agree - high confidence
            np.where(
                df['method_agreement'] == 2,
                df['if_score'] * 1.05,  # 2 agree - moderate boost
                np.where(
                    if_flagged,
                    df['if_score'] * 0.9,  # IF-only - slight reduction
                    np.where(
                        df['method_agreement'] == 1,
                        np.maximum(df['entropy_anomaly_score'], df['behavioral_score']) * 0.5,  # Only M2/M3
                        0.0  # No method flagged
                    )
                )
            )
        )

        # Normalize method_agreement for reporting
        df['method_agreement'] = df['method_agreement'] / 3.0

        # Flag as suspicious - use lower threshold since scores are now cleaner
        df['is_suspicious'] = df['final_anomaly_score'] > 0.5

        suspicious_count = df['is_suspicious'].sum()
        suspicious_pct = (suspicious_count / len(df)) * 100

        print(f"    Final suspicious flows: {suspicious_count} ({suspicious_pct:.2f}%)")
        print(f"    Ensemble score range: [{df['ensemble_score'].min():.3f}, {df['ensemble_score'].max():.3f}]")
        print(f"    Final score range: [{df['final_anomaly_score'].min():.3f}, {df['final_anomaly_score'].max():.3f}]")

        return df

    def generate_report(self, df):
        """Generate summary report of detection results."""
        print("\n" + "="*70)
        print("ANOMALY DETECTION SUMMARY REPORT")
        print("="*70)

        suspicious = df[df['is_suspicious']]

        print(f"\nTotal Flows Analyzed: {len(df)}")
        print(f"Suspicious Flows Detected: {len(suspicious)} ({len(suspicious)/len(df)*100:.2f}%)")

        print("\n--- Method Breakdown ---")
        print(f"Isolation Forest Anomalies: {(df['if_prediction'] == -1).sum()}")
        print(f"Low Entropy Flows: {(df['entropy_score'] < self.entropy_threshold).sum()}")
        print(f"Behavioral Deviations: {(df['behavioral_score'] > 0.5).sum()}")

        if len(suspicious) > 0:
            print("\n--- Top 10 Most Suspicious Flows ---")
            top_suspicious = suspicious.nlargest(10, 'final_anomaly_score')

            for idx, row in top_suspicious.iterrows():
                print(f"\nFlow #{idx}:")
                print(f"  {row['srcip']}:{row['sport']} -> {row['dstip']}:{row['dsport']}")
                print(f"  Protocol: {row['proto']}, Service: {row['service']}")
                print(f"  Anomaly Score: {row['final_anomaly_score']:.3f}")
                print(f"  IF: {row['if_score']:.3f} | Entropy: {row['entropy_anomaly_score']:.3f} | Behavioral: {row['behavioral_score']:.3f}")
                print(f"  Bytes/sec: {row['bytes_per_sec']:.1f}, Packets/sec: {row['packets_per_sec']:.1f}")

        print("\n" + "="*70)

    def save_results(self, df, output_file='detection_results.csv'):
        """Save detailed results to CSV."""
        result_cols = [
            'srcip', 'sport', 'dstip', 'dsport', 'proto', 'service', 'state',
            'dur', 'sbytes', 'dbytes', 'Spkts', 'Dpkts',
            'if_score', 'entropy_anomaly_score', 'behavioral_score',
            'ensemble_score', 'final_anomaly_score', 'method_agreement', 'is_suspicious'
        ]

        # Filter to available columns
        available_cols = [col for col in result_cols if col in df.columns]

        output_df = df[available_cols].copy()
        output_df.to_csv(output_file, index=False)
        print(f"\n[*] Results saved to: {output_file}")
        print(f"    Columns: {len(available_cols)}, Rows: {len(output_df)}")

    def run_detection(self, file_paths, output_file='detection_results.csv'):
        """Main detection pipeline."""
        print("="*70)
        print("STATISTICAL NETWORK TRAFFIC ANOMALY DETECTION")
        print("="*70)

        # Load data
        df = self.load_data(file_paths)

        # Feature engineering
        df = self.engineer_features(df)

        # Run three detection methods
        df = self.method1_isolation_forest(df)
        df = self.method2_entropy_analysis(df)
        df = self.method3_behavioral_profiling(df)

        # Combine results
        df = self.ensemble_scoring(df)

        # Generate report
        self.generate_report(df)

        # Save results
        self.save_results(df, output_file)

        return df


def main():
    """Main execution function."""
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Configuration
    file_paths = [
        os.path.join(base_dir, 'data', 'UNSW-NB15_1.csv')
    ]

    # Initialize detector with optimized thresholds
    detector = StatisticalAnomalyDetector(
        contamination=0.03,       # Slightly above attack rate for better recall
        entropy_threshold=2.0,    # Unused (kept for compatibility)
        zscore_threshold=2.5      # Reduced from 3.0 for better sensitivity
    )

    # Run detection
    detector.run_detection(file_paths, output_file=os.path.join(base_dir, 'data', 'detection_results.csv'))

    print("\n[*] Detection complete!")


if __name__ == "__main__":
    main()
