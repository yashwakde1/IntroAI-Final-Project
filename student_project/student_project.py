# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is None:
        root = Path(__file__).resolve().parent.parent

        files = [
            root / "student-mat-mini.csv",
            root / "datasets/student-mat-mini.csv",
            root / "datasets/student-mat.csv",
            root / "student-mat.csv"
        ]

        # Find the dataset
        for file in files:
            if file.exists():
                path = file
                break

    if path is None:
        raise FileNotFoundError("Dataset not found")

    # Load the CSV file
    df = pd.read_csv(path, sep=None, engine="python")

    return df
    
    


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()

    # Calculate mean grade and median absences
    mean_G3 = df["G3"].mean()
    median_absences = df["absences"].median()

    stats = {
        "mean_G3": float(mean_G3),
        "median_absences": float(median_absences)
    }

    return stats


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()

    # Calculate correlation between numeric columns
    corr = df.corr(numeric_only=True)

    return corr



def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()

    # Create the target variable
    at_risk = (df["G3"] < 10).astype(int)

    # Remove grade columns to avoid data leakage
    df = df.drop(columns=["G1", "G2", "G3"])

    # Handle missing values
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            median = df[col].median()

            if pd.isna(median):
                median = 0

            df[col] = df[col].fillna(median)

        else:
            mode = df[col].mode()

            if len(mode) > 0:
                df[col] = df[col].fillna(mode.iloc[0])
            else:
                df[col] = df[col].astype(object).fillna("Unknown")

    # Convert categorical columns into numeric columns
    df = pd.get_dummies(df, dtype=int)

    # Scale all features between 0 and 1
    df = df.astype(float)

    for col in df.columns:
        min_val = df[col].min()
        max_val = df[col].max()

        if max_val != min_val:
            df[col] = (df[col] - min_val) / (max_val - min_val)
        else:
            df[col] = 0.0

    # Add the target column back
    df["at_risk"] = at_risk

    return df


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")
    
    if X_train is None or y_train is None:
        raise ValueError("Training data is required")

    # Get feature columns
    columns = list(range(X_train.shape[1]))

    # Create preprocessor
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), columns)
    ])

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    classifier = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    model.fit(X_train, y_train)

    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X = np.asarray(X)
        y = np.asarray(y, dtype=int).ravel()

        self.tree = self.build_tree(X, y, 0)

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        X = np.asarray(X)

        predictions = []

        for x in X:
            prediction = self.predict_sample(x, self.tree)
            predictions.append(prediction)

        return np.array(predictions)
    # Calculate Gini impurity
    def gini(self, y):
        if len(y) == 0:
            return 0

        counts = np.bincount(y)
        probabilities = counts / len(y)

        return 1 - np.sum(probabilities ** 2)

    # Find the best feature and threshold
    def best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_gini = self.gini(y)

        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                left = X[:, feature] <= threshold
                right = X[:, feature] > threshold

                if np.sum(left) == 0 or np.sum(right) == 0:
                    continue

                left_gini = self.gini(y[left])
                right_gini = self.gini(y[right])

                score = (
                    np.sum(left) * left_gini
                    + np.sum(right) * right_gini
                ) / len(y)

                if score < best_gini:
                    best_gini = score
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    # Build the tree recursively
    def build_tree(self, X, y, depth):
        majority = np.argmax(np.bincount(y))

        # Stop if all labels are the same
        if len(np.unique(y)) == 1:
            return majority

        # Check maximum depth
        if self.max_depth is not None:
            if depth >= self.max_depth:
                return majority

        feature, threshold = self.best_split(X, y)

        # Stop if no useful split is found
        if feature is None:
            return majority

        left = X[:, feature] <= threshold
        right = X[:, feature] > threshold

        left_tree = self.build_tree(X[left], y[left], depth + 1)
        right_tree = self.build_tree(X[right], y[right], depth + 1)

        return {
            "feature": feature,
            "threshold": threshold,
            "left": left_tree,
            "right": right_tree
        }

    # Predict the label for a single sample
    def predict_sample(self, x, tree):
        if not isinstance(tree, dict):
            return tree

        if x[tree["feature"]] <= tree["threshold"]:
            return self.predict_sample(x, tree["left"])
        else:
            return self.predict_sample(x, tree["right"])
  

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.asarray(X)
        y = np.asarray(y, dtype=int).ravel()

        self.trees = []
        rng = np.random.default_rng(self.random_state)

        if self.sample_size is None:
            sample_size = len(X)
        else:
            sample_size = self.sample_size

        for i in range(self.n_estimators):

            # Select random samples with replacement
            indices = rng.choice(
                len(X),
                size=sample_size,
                replace=True
            )

            X_sample = X[indices]
            y_sample = y[indices]

            # Train a decision tree
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_sample, y_sample)

            self.trees.append(tree)

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        X = np.asarray(X)

        predictions = []

        # Get predictions from all trees
        for tree in self.trees:
            predictions.append(tree.predict(X))

        predictions = np.array(predictions)

        final_predictions = []

        # Majority voting
        for i in range(len(X)):
            votes = predictions[:, i]
            majority = np.argmax(np.bincount(votes))
            final_predictions.append(majority)

        return np.array(final_predictions)
