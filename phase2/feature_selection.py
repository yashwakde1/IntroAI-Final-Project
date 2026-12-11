

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, mutual_info_classif


from student_project.student_project import (
    load_data,
    train_gb_pipeline,
    RandomForest
)

# Load dataset
df = load_data("datasets/student-mat.csv")

# Create target and remove grade columns
y = (df["G3"] < 10).astype(int)
X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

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
    ("encoder", OneHotEncoder(handle_unknown="ignore",
                              sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

# Fit preprocessing only on training data
X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)

# Feature selection using mutual information
feature_names = preprocessor.get_feature_names_out()

print("\n----- Feature Selection -----")
print("Original number of features:", X_train.shape[1])

# Calculate mutual information for discrete features
def mi_score(X, y):
    X_discrete = np.zeros(X.shape, dtype=int)

    # Convert discrete values into integer codes
    for i in range(X.shape[1]):
        values, indices = np.unique(
            X[:, i],
            return_inverse=True
        )

        X_discrete[:, i] = indices

    return mutual_info_classif(
        X_discrete,
        y,
        discrete_features=True,
        random_state=42
    )


# Select the top 15 features
selector = SelectKBest(score_func=mi_score, k=15)

# Fit feature selection only on training data
X_train = selector.fit_transform(X_train, y_train)
X_val = selector.transform(X_val)

# Get selected feature names
selected_features = feature_names[selector.get_support()]

print("Selected number of features:", X_train.shape[1])

print("\nSelected Features:")

for feature in selected_features:
    print(feature)

# Train Gradient Boosting
gb = train_gb_pipeline(X_train, y_train)

gb_pred = gb.predict(X_val)
gb_prob = gb.predict_proba(X_val)[:, 1]

# Train Random Forest
rf = RandomForest(n_estimators=10, random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_val)

# Calculate probability using tree votes
votes = []

for tree in rf.trees:
    votes.append(tree.predict(X_val))

rf_prob = np.mean(votes, axis=0)

# Display dataset information
print("\nDataset Information")
print("Total samples:", len(df))
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# Gradient Boosting results
print("\n----- Gradient Boosting -----")
print("Accuracy:", round(accuracy_score(y_val, gb_pred), 4))
print("Precision:", round(precision_score(y_val, gb_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_val, gb_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_val, gb_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, gb_prob), 4))

# Random Forest results
print("\n----- Random Forest -----")
print("Accuracy:", round(accuracy_score(y_val, rf_pred), 4))
print("Precision:", round(precision_score(y_val, rf_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_val, rf_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_val, rf_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_val, rf_prob), 4))