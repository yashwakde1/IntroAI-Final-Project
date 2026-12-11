import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone

from student_project.student_project import (
    load_data,
    train_gb_pipeline,
    RandomForest
)

# Load full dataset
df = load_data("datasets/student-mat.csv")

# Create target and remove grade columns
y = (df["G3"] < 10).astype(int)
X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

# Check for data leakage
assert not {"G1", "G2", "G3", "at_risk"} & set(X.columns)

# Split data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Identify numeric and categorical columns
numeric_cols = X_train.select_dtypes(include="number").columns
categorical_cols = X_train.select_dtypes(exclude="number").columns

# Preprocess numeric columns
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", MinMaxScaler())
])

# Preprocess categorical columns
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])


# Train base models and return prediction scores
def base_predictions(Xtr, ytr, Xte):

    # Train Gradient Boosting
    gb = train_gb_pipeline(Xtr, ytr)
    gb_prob = gb.predict_proba(Xte)[:, 1]

    # Train Random Forest from scratch
    rf = RandomForest(n_estimators=10, random_state=42)
    rf.fit(Xtr, ytr)

    # Calculate Random Forest vote scores
    votes = []

    for tree in rf.trees:
        votes.append(tree.predict(Xte))

    rf_prob = np.mean(votes, axis=0)

    # Train Logistic Regression
    lr = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    lr.fit(Xtr, ytr)
    lr_prob = lr.predict_proba(Xte)[:, 1]

    # Combine predictions from all three models
    return np.column_stack((gb_prob, rf_prob, lr_prob))


# Create 5-fold stratified cross-validation
kf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Store out-of-fold predictions
oof_predictions = np.zeros((len(X_train), 3))

print("\n----- Stacking Ensemble -----")

# Train base models on each fold
for fold, (train_idx, val_idx) in enumerate(
        kf.split(X_train, y_train)):

    print("Training fold:", fold + 1)

    Xtr = X_train.iloc[train_idx]
    Xte = X_train.iloc[val_idx]
    ytr = y_train.iloc[train_idx]

    # Fit preprocessing only on the training fold
    fold_preprocessor = clone(preprocessor)

    Xtr = fold_preprocessor.fit_transform(Xtr)
    Xte = fold_preprocessor.transform(Xte)

    # Store predictions for the held-out fold
    oof_predictions[val_idx] = base_predictions(
        Xtr, ytr, Xte
    )

# Train the meta-classifier with class balancing
meta_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

meta_model.fit(oof_predictions, y_train)

# Preprocess the complete training and validation sets
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

# Train base models using the complete training set
val_predictions = base_predictions(
    X_train_processed,
    y_train,
    X_val_processed
)

# Generate final stacking predictions
stack_pred = meta_model.predict(val_predictions)
stack_prob = meta_model.predict_proba(val_predictions)[:, 1]

# Display dataset information
print("\nDataset Information")
print("Total samples:", len(df))
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# Display stacking results
print("\n----- Stacking Results -----")

print("Accuracy:", round(
    accuracy_score(y_val, stack_pred), 4))

print("Precision:", round(
    precision_score(y_val, stack_pred, zero_division=0), 4))

print("Recall:", round(
    recall_score(y_val, stack_pred, zero_division=0), 4))

print("F1 Score:", round(
    f1_score(y_val, stack_pred, zero_division=0), 4))

print("ROC-AUC:", round(
    roc_auc_score(y_val, stack_prob), 4))

# Display meta-classifier coefficients
print("\nMeta-classifier coefficients:")

print("Gradient Boosting:",
      round(meta_model.coef_[0][0], 4))

print("Random Forest:",
      round(meta_model.coef_[0][1], 4))

print("Logistic Regression:",
      round(meta_model.coef_[0][2], 4))