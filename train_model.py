"""
train_model.py
--------------
Train a RandomForestClassifier on the generated dataset and save it as model.pkl.

Usage:
  python generate_dataset.py   # first generate the data
  python train_model.py        # then train and save the model

Output: models/model.pkl
"""

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from feature_extraction import FEATURE_NAMES

# Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "sample_dataset.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "model.pkl")
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


def load_data(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the dataset CSV and return (X, y).
    X: feature matrix, shape (n_samples, n_features)
    y: label array, shape (n_samples,)
    """
    df = pd.read_csv(csv_path)

    # Ensure all expected features are present
    missing = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing features: {missing}")

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(int)
    return X, y


def build_model() -> Pipeline:
    """
    Build an sklearn Pipeline:
      1. StandardScaler  — normalize features to zero mean / unit variance
      2. RandomForestClassifier — ensemble of 200 decision trees

    Using a pipeline ensures the same preprocessing is applied at inference.
    """
    clf = RandomForestClassifier(
        n_estimators=200,        # number of trees
        max_depth=12,            # prevent overfitting
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced", # handle any class imbalance
        random_state=42,
        n_jobs=-1,               # use all CPU cores
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])
    return pipeline


def train(data_path: str = DATA_PATH, model_path: str = MODEL_PATH) -> None:
    """
    Full training pipeline:
      1. Load data
      2. Train/test split
      3. Fit model
      4. Evaluate
      5. Save to disk
    """
    print(f"Loading dataset from '{data_path}'...")
    X, y = load_data(data_path)
    print(f"  Loaded {len(X)} samples with {X.shape[1]} features")
    print(f"  Label distribution: { {int(k): int(v) for k,v in zip(*np.unique(y, return_counts=True))} }")

    # Split into train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build and train model
    print("\nTraining RandomForestClassifier...")
    model = build_model()
    model.fit(X_train, y_train)

    # Evaluate on test set
    y_pred = model.predict(X_test)
    print("\n=== Test Set Evaluation ===")
    print(classification_report(y_test, y_pred, target_names=["Bad", "Okay", "Smooth"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Cross-validation score
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    print(f"\n5-Fold CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Feature importance (from the underlying RF inside the pipeline)
    rf = model.named_steps["clf"]
    importances = rf.feature_importances_
    print("\nFeature Importances:")
    for name, imp in sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1]):
        bar = "█" * int(imp * 40)
        print(f"  {name:35s} {imp:.4f}  {bar}")

    # Save the full pipeline (scaler + model) to disk
    joblib.dump(model, model_path)
    print(f"\nModel saved to '{model_path}'")


if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print(f"Dataset not found at '{DATA_PATH}'.")
        print("Run: python generate_dataset.py")
        exit(1)
    train()
