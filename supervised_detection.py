#!/usr/bin/env python3
"""
Supervised Machine Learning Attack Detection System
Trains multiple ML models on UNSW-NB15 dataset to maximize precision.

Models: XGBoost, Random Forest, LightGBM, Gradient Boosting
Focus: Maximum precision with acceptable recall
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_score,
    recall_score, f1_score, accuracy_score, roc_auc_score
)
import warnings
import pickle
from datetime import datetime

warnings.filterwarnings('ignore')

# Try to import optional packages
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except (ImportError, Exception) as e:
    XGBOOST_AVAILABLE = False
    xgb = None
    print(f"[!] XGBoost not available: {str(e)[:50]}")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except (ImportError, Exception) as e:
    LIGHTGBM_AVAILABLE = False
    lgb = None
    print(f"[!] LightGBM not available: {str(e)[:50]}")


class SupervisedAttackDetector:
    """
    Supervised ML-based attack detector optimized for precision.
    """

    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = []
        self.best_model = None
        self.best_model_name = None

    def load_data(self, file_paths):
        """Load and combine multiple CSV files."""
        print("=" * 70)
        print("SUPERVISED ATTACK DETECTION - DATA LOADING")
        print("=" * 70)

        dfs = []
        for path in file_paths:
            df = pd.read_csv(path)
            dfs.append(df)
            print(f"[*] Loaded {len(df):,} records from {path.split('/')[-1]}")

        combined_df = pd.concat(dfs, ignore_index=True)
        print(f"[*] Total records: {len(combined_df):,}")

        # Handle missing labels - remove rows with NaN labels
        if combined_df['label'].isnull().any():
            nan_count = combined_df['label'].isnull().sum()
            print(f"[!] Removing {nan_count:,} rows with missing labels")
            combined_df = combined_df[combined_df['label'].notna()].copy()

        # Ensure label is integer
        combined_df['label'] = combined_df['label'].astype(int)

        # Show class distribution
        attack_count = combined_df['label'].sum()
        normal_count = len(combined_df) - attack_count
        print(f"[*] Normal flows: {normal_count:,} ({normal_count/len(combined_df)*100:.2f}%)")
        print(f"[*] Attack flows: {attack_count:,} ({attack_count/len(combined_df)*100:.2f}%)")

        return combined_df

    def prepare_features(self, df):
        """Prepare features for ML training."""
        print("\n" + "=" * 70)
        print("FEATURE PREPARATION")
        print("=" * 70)

        df = df.copy()

        # Columns to exclude (identifiers and labels)
        exclude_cols = ['srcip', 'dstip', 'sport', 'dsport', 'Stime', 'Ltime',
                        'label', 'attack_cat']

        # Categorical columns to encode
        categorical_cols = ['proto', 'service', 'state']

        # Identify numerical columns
        numerical_cols = [col for col in df.columns
                         if col not in exclude_cols + categorical_cols
                         and df[col].dtype in ['int64', 'float64']]

        print(f"[*] Numerical features: {len(numerical_cols)}")
        print(f"[*] Categorical features: {len(categorical_cols)}")

        # Replace inf values first
        df = df.replace([np.inf, -np.inf], np.nan)

        # Handle missing values in numerical columns
        for col in numerical_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)

        # Encode categorical columns
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna('unknown').astype(str)
                le = LabelEncoder()
                df[col + '_encoded'] = le.fit_transform(df[col])
                self.label_encoders[col] = le

        # Build feature list
        self.feature_columns = numerical_cols + [col + '_encoded' for col in categorical_cols
                                                  if col in df.columns]

        # Final check - fill any remaining NaNs with 0
        for col in self.feature_columns:
            if df[col].isnull().any():
                print(f"    Filling remaining NaNs in {col}")
                df[col] = df[col].fillna(0)

        print(f"[*] Total features for training: {len(self.feature_columns)}")

        # Verify no NaNs remain
        nan_cols = [col for col in self.feature_columns if df[col].isnull().any()]
        if nan_cols:
            print(f"[!] Warning: {len(nan_cols)} columns still have NaN values")

        return df

    def create_train_test_split(self, df, test_size=0.2, random_state=42):
        """Create stratified train/test split."""
        print("\n[*] Creating stratified train/test split...")

        X = df[self.feature_columns].values
        y = df['label'].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        print(f"    Training set: {len(X_train):,} samples")
        print(f"    Test set: {len(X_test):,} samples")
        print(f"    Training attacks: {y_train.sum():,} ({y_train.sum()/len(y_train)*100:.2f}%)")
        print(f"    Test attacks: {y_test.sum():,} ({y_test.sum()/len(y_test)*100:.2f}%)")

        return X_train_scaled, X_test_scaled, y_train, y_test

    def train_xgboost(self, X_train, y_train):
        """Train XGBoost classifier optimized for precision."""
        if not XGBOOST_AVAILABLE:
            print("\n[1] XGBoost not available, skipping...")
            return None

        print("\n[1] Training XGBoost...")

        # Calculate scale_pos_weight for imbalanced data
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count

        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='binary:logistic',
            eval_metric='aucpr',
            random_state=42,
            n_jobs=-1,
            use_label_encoder=False
        )

        model.fit(X_train, y_train, verbose=False)
        self.models['XGBoost'] = model
        print("    XGBoost trained successfully")

        return model

    def train_extra_trees(self, X_train, y_train):
        """Train Extra Trees classifier (alternative to XGBoost)."""
        print("\n[5] Training Extra Trees...")

        model = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        self.models['ExtraTrees'] = model
        print("    Extra Trees trained successfully")

        return model

    def train_random_forest(self, X_train, y_train):
        """Train Random Forest classifier."""
        print("\n[2] Training Random Forest...")

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        self.models['RandomForest'] = model
        print("    Random Forest trained successfully")

        return model

    def train_gradient_boosting(self, X_train, y_train):
        """Train Gradient Boosting classifier."""
        print("\n[3] Training Gradient Boosting...")

        # Subsample for speed (GB is slower)
        if len(X_train) > 100000:
            indices = np.random.choice(len(X_train), 100000, replace=False)
            X_sub = X_train[indices]
            y_sub = y_train[indices]
        else:
            X_sub, y_sub = X_train, y_train

        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            min_samples_split=5,
            subsample=0.8,
            random_state=42
        )

        model.fit(X_sub, y_sub)
        self.models['GradientBoosting'] = model
        print("    Gradient Boosting trained successfully")

        return model

    def train_lightgbm(self, X_train, y_train):
        """Train LightGBM classifier."""
        if not LIGHTGBM_AVAILABLE:
            print("\n[4] LightGBM not available, skipping...")
            return None

        print("\n[4] Training LightGBM...")

        # Calculate class weights
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count

        model = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )

        model.fit(X_train, y_train)
        self.models['LightGBM'] = model
        print("    LightGBM trained successfully")

        return model

    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model and return metrics."""
        y_pred = model.predict(X_test)

        # For models with predict_proba, get probabilities
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_prob)
        else:
            roc_auc = None

        metrics = {
            'model': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc
        }

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['TP'] = cm[1, 1]
        metrics['TN'] = cm[0, 0]
        metrics['FP'] = cm[0, 1]
        metrics['FN'] = cm[1, 0]

        return metrics, y_pred

    def compare_models(self, X_test, y_test):
        """Evaluate and compare all trained models."""
        print("\n" + "=" * 70)
        print("MODEL COMPARISON")
        print("=" * 70)

        results = []

        for name, model in self.models.items():
            metrics, y_pred = self.evaluate_model(model, X_test, y_test, name)
            results.append(metrics)

            print(f"\n--- {name} ---")
            print(f"Precision: {metrics['precision']:.4f}")
            print(f"Recall:    {metrics['recall']:.4f}")
            print(f"F1-Score:  {metrics['f1']:.4f}")
            print(f"Accuracy:  {metrics['accuracy']:.4f}")
            if metrics['roc_auc']:
                print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
            print(f"TP: {metrics['TP']:,} | TN: {metrics['TN']:,} | FP: {metrics['FP']:,} | FN: {metrics['FN']:,}")

        # Create comparison DataFrame
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('precision', ascending=False)

        print("\n" + "=" * 70)
        print("PRECISION RANKING (Primary Metric)")
        print("=" * 70)
        print(f"\n{'Rank':<6}{'Model':<20}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}{'Accuracy':<12}")
        print("-" * 74)

        for rank, (_, row) in enumerate(results_df.iterrows(), 1):
            print(f"{rank:<6}{row['model']:<20}{row['precision']:<12.4f}{row['recall']:<12.4f}{row['f1']:<12.4f}{row['accuracy']:<12.4f}")

        # Select best model by precision
        best_idx = results_df['precision'].idxmax()
        self.best_model_name = results_df.loc[best_idx, 'model']
        self.best_model = self.models[self.best_model_name]

        print(f"\n*** BEST MODEL (by precision): {self.best_model_name} ***")

        return results_df

    def detailed_evaluation(self, X_test, y_test, df_test=None):
        """Detailed evaluation of the best model."""
        print("\n" + "=" * 70)
        print(f"DETAILED EVALUATION: {self.best_model_name}")
        print("=" * 70)

        y_pred = self.best_model.predict(X_test)

        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Attack']))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print(f"{'':>20} | Predicted Normal | Predicted Attack")
        print("-" * 60)
        print(f"{'Actual Normal':>20} | {cm[0,0]:>16,} | {cm[0,1]:>16,}")
        print(f"{'Actual Attack':>20} | {cm[1,0]:>16,} | {cm[1,1]:>16,}")

        # Feature importance (if available)
        if hasattr(self.best_model, 'feature_importances_'):
            print("\nTop 15 Most Important Features:")
            importance = self.best_model.feature_importances_
            feature_importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': importance
            }).sort_values('importance', ascending=False)

            for i, row in feature_importance.head(15).iterrows():
                print(f"  {row['feature']:<30} {row['importance']:.4f}")

    def save_best_model(self, filepath='best_model.pkl'):
        """Save the best model to disk."""
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'label_encoders': self.label_encoders
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"\n[*] Best model saved to: {filepath}")

    def run_training(self, file_paths):
        """Main training pipeline."""
        start_time = datetime.now()

        # Load data
        df = self.load_data(file_paths)

        # Prepare features
        df = self.prepare_features(df)

        # Split data
        X_train, X_test, y_train, y_test = self.create_train_test_split(df)

        # Train models
        print("\n" + "=" * 70)
        print("MODEL TRAINING")
        print("=" * 70)

        self.train_xgboost(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_gradient_boosting(X_train, y_train)
        self.train_lightgbm(X_train, y_train)
        self.train_extra_trees(X_train, y_train)

        # Compare models
        results_df = self.compare_models(X_test, y_test)

        # Detailed evaluation of best model
        self.detailed_evaluation(X_test, y_test)

        # Save best model
        import os
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.save_best_model(os.path.join(base_dir, 'data', 'best_attack_detector.pkl'))

        # Training summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()

        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Total training time: {duration:.1f} seconds")
        print(f"Best model: {self.best_model_name}")

        # Final metrics
        y_pred = self.best_model.predict(X_test)
        print(f"\n*** FINAL METRICS (Test Set) ***")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
        print(f"F1-Score:  {f1_score(y_test, y_pred):.4f}")
        print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")

        return results_df


def main():
    """Main execution function."""
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))

    file_paths = [
        os.path.join(base_dir, 'data', 'UNSW-NB15_1.csv'),
        os.path.join(base_dir, 'data', 'UNSW-NB15_2.csv')
    ]

    detector = SupervisedAttackDetector()
    results = detector.run_training(file_paths)

    print("\n[*] Training complete!")


if __name__ == "__main__":
    main()
