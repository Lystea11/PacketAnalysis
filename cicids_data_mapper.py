#!/usr/bin/env python3
"""
CICIDS to UNSW-NB15 Feature Mapper

Maps CICIDS dataset features to UNSW-NB15 format for cross-dataset model testing.
Note: Many features cannot be directly mapped, resulting in potential performance degradation.
"""

import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')


class CICIDSMapper:
    """Maps CICIDS dataset to UNSW-NB15 feature format."""

    # Features expected by the UNSW-NB15 trained model
    UNSW_FEATURES = [
        'dur', 'sbytes', 'dbytes', 'sttl', 'dttl', 'sloss', 'dloss',
        'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb',
        'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len', 'Sjit', 'Djit',
        'Sintpkt', 'Dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports',
        'ct_state_ttl', 'ct_flw_http_mthd', 'is_ftp_login', 'ct_srv_src',
        'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm',
        'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'proto_encoded', 'service_encoded',
        'state_encoded'
    ]

    def __init__(self):
        self.original_labels = None

    def load_cicids_data(self, file_paths):
        """Load CICIDS CSV files and return combined DataFrame."""
        print("=" * 70)
        print("CICIDS DATA LOADING")
        print("=" * 70)

        dfs = []
        for path in file_paths:
            df = pd.read_csv(path)
            # Clean column names (strip whitespace)
            df.columns = df.columns.str.strip()
            dfs.append(df)
            print(f"[*] Loaded {len(df):,} records from {path.split('/')[-1]}")

        combined_df = pd.concat(dfs, ignore_index=True)
        print(f"[*] Total records: {len(combined_df):,}")

        # Store original labels for per-attack analysis
        self.original_labels = combined_df['Label'].copy()

        # Show label distribution
        label_counts = combined_df['Label'].value_counts()
        print("\n[*] Label distribution:")
        for label, count in label_counts.items():
            pct = count / len(combined_df) * 100
            print(f"    {label}: {count:,} ({pct:.2f}%)")

        return combined_df

    def map_to_unsw_format(self, cicids_df):
        """Transform CICIDS features to UNSW-NB15 format."""
        print("\n" + "=" * 70)
        print("FEATURE MAPPING (CICIDS -> UNSW-NB15)")
        print("=" * 70)

        df = cicids_df.copy()

        # Clean column names
        df.columns = df.columns.str.strip()

        # Replace infinity values with NaN for proper handling
        df = df.replace([np.inf, -np.inf], np.nan)

        # Create new DataFrame with UNSW features
        unsw_df = pd.DataFrame(index=df.index)

        # === MAPPABLE FEATURES ===
        print("\n[*] Mapping available features:")

        # Duration: CICIDS is in microseconds, UNSW is in seconds
        unsw_df['dur'] = df['Flow Duration'].fillna(0) / 1e6
        print("    dur <- Flow Duration (converted to seconds)")

        # Bytes
        unsw_df['sbytes'] = df['Total Length of Fwd Packets'].fillna(0)
        unsw_df['dbytes'] = df['Total Length of Bwd Packets'].fillna(0)
        print("    sbytes <- Total Length of Fwd Packets")
        print("    dbytes <- Total Length of Bwd Packets")

        # Packet counts
        unsw_df['Spkts'] = df['Total Fwd Packets'].fillna(0)
        unsw_df['Dpkts'] = df['Total Backward Packets'].fillna(0)
        print("    Spkts <- Total Fwd Packets")
        print("    Dpkts <- Total Backward Packets")

        # Mean packet sizes
        unsw_df['smeansz'] = df['Fwd Packet Length Mean'].fillna(0)
        unsw_df['dmeansz'] = df['Bwd Packet Length Mean'].fillna(0)
        print("    smeansz <- Fwd Packet Length Mean")
        print("    dmeansz <- Bwd Packet Length Mean")

        # Inter-packet arrival time (convert from microseconds to milliseconds)
        unsw_df['Sintpkt'] = df['Fwd IAT Mean'].fillna(0) / 1000
        unsw_df['Dintpkt'] = df['Bwd IAT Mean'].fillna(0) / 1000
        print("    Sintpkt <- Fwd IAT Mean (converted to ms)")
        print("    Dintpkt <- Bwd IAT Mean (converted to ms)")

        # Window sizes
        unsw_df['swin'] = df['Init_Win_bytes_forward'].fillna(0)
        unsw_df['dwin'] = df['Init_Win_bytes_backward'].fillna(0)
        print("    swin <- Init_Win_bytes_forward")
        print("    dwin <- Init_Win_bytes_backward")

        # Load (bits per second) - approximate from Flow Bytes/s
        unsw_df['Sload'] = df['Flow Bytes/s'].fillna(0) * 8  # Convert to bits/s
        unsw_df['Dload'] = 0  # No separate backward flow rate in CICIDS
        print("    Sload <- Flow Bytes/s * 8 (approximate)")

        # Jitter - approximate from IAT std
        unsw_df['Sjit'] = df['Fwd IAT Std'].fillna(0) / 1000
        unsw_df['Djit'] = df['Bwd IAT Std'].fillna(0) / 1000
        print("    Sjit <- Fwd IAT Std (approximate jitter)")
        print("    Djit <- Bwd IAT Std (approximate jitter)")

        # === UNMAPPABLE FEATURES (set to 0) ===
        print("\n[*] Features with no equivalent (set to 0):")
        unmappable = [
            'sttl', 'dttl',        # TTL values
            'sloss', 'dloss',      # Packet loss
            'stcpb', 'dtcpb',      # TCP base sequence numbers
            'trans_depth',          # HTTP transaction depth
            'res_bdy_len',          # Response body length
            'tcprtt', 'synack', 'ackdat',  # TCP timing
            'is_sm_ips_ports',      # Same IP/port flag
            'ct_state_ttl',         # Connection tracking
            'ct_flw_http_mthd',     # HTTP method count
            'is_ftp_login',         # FTP login flag
            'ct_srv_src', 'ct_srv_dst',    # Service connection counts
            'ct_dst_ltm', 'ct_src_ltm',    # Destination/source lifetime
            'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm',
            'proto_encoded', 'service_encoded', 'state_encoded'  # Categorical
        ]

        for feature in unmappable:
            unsw_df[feature] = 0
        print(f"    {len(unmappable)} features set to 0")

        # Ensure column order matches expected features
        unsw_df = unsw_df[self.UNSW_FEATURES]

        # Final cleanup - fill any remaining NaN with 0
        unsw_df = unsw_df.fillna(0)

        # Convert labels: BENIGN -> 0, any attack -> 1
        labels = (df['Label'] != 'BENIGN').astype(int)

        print(f"\n[*] Output shape: {unsw_df.shape}")
        print(f"[*] Features mapped: {len(self.UNSW_FEATURES)}")
        print(f"[*] Attack samples: {labels.sum():,} ({labels.sum()/len(labels)*100:.2f}%)")
        print(f"[*] Normal samples: {(1-labels).sum():,}")

        return unsw_df, labels.values

    def get_original_labels(self):
        """Return original string labels for per-attack analysis."""
        return self.original_labels


def load_and_transform(file_paths):
    """Convenience function to load and transform CICIDS data."""
    mapper = CICIDSMapper()
    cicids_df = mapper.load_cicids_data(file_paths)
    unsw_df, labels = mapper.map_to_unsw_format(cicids_df)
    return unsw_df, labels, mapper.get_original_labels()


if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Test the mapper
    file_paths = [
        os.path.join(base_dir, 'data', 'Monday-WorkingHours.pcap_ISCX.csv'),
        os.path.join(base_dir, 'data', 'Tuesday-WorkingHours.pcap_ISCX.csv')
    ]

    unsw_df, labels, original_labels = load_and_transform(file_paths)
    print("\n[*] Transformation complete!")
    print(f"    Feature matrix shape: {unsw_df.shape}")
    print(f"    Labels shape: {labels.shape}")
