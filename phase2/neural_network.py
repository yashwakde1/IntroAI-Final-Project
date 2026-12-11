import numpy as np

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.base import clone

from student_project.student_project import load_data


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

# Create 5-fold stratified cross-validation
kf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Neural network configurations to test
architectures = [(4,), (8,)]
alpha_values = [10.0, 30.0, 100.0]

best_score = -1
best_architecture = None
best_alpha = None

print("\n----- Neural Network Parameter Testing -----")

# Test different network configurations
for architecture in architectures:

    for alpha in alpha_values:

        scores = []

        # Train and evaluate each fold
        for train_idx, val_idx in kf.split(X_train, y_train):

            Xtr = X_train.iloc[train_idx]
            Xte = X_train.iloc[val_idx]

            ytr = y_train.iloc[train_idx]
            yte = y_train.iloc[val_idx]

            # Fit preprocessing only on the training fold
            fold_preprocessor = clone(preprocessor)

            Xtr = fold_preprocessor.fit_transform(Xtr)
            Xte = fold_preprocessor.transform(Xte)

            # Calculate balanced sample weights
            weights = compute_sample_weight(
                class_weight="balanced",
                y=ytr
            )

            # Create neural network
            model = MLPClassifier(
                hidden_layer_sizes=architecture,
                activation="tanh",
                solver="lbfgs",
                alpha=alpha,
                max_iter=1000,
                random_state=42
            )

            # Train model
            model.fit(
                Xtr,
                ytr,
                sample_weight=weights
            )

            # Predict held-out fold
            predictions = model.predict(Xte)

            # Calculate F1 score
            score = f1_score(
                yte,
                predictions,
                zero_division=0
            )

            scores.append(score)

        # Calculate average cross-validation score
        mean_score = np.mean(scores)

        print(
            "Architecture:", architecture,
            "| Alpha:", alpha,
            "| CV F1:", round(mean_score, 4)
        )

        # Save best configuration
        if mean_score > best_score:
            best_score = mean_score
            best_architecture = architecture
            best_alpha = alpha


# Display best configuration
print("\n----- Best Configuration -----")
print("Best architecture:", best_architecture)
print("Best alpha:", best_alpha)
print("Best CV F1 Score:", round(best_score, 4))

# Preprocess complete training and validation sets
X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)

# Calculate balanced weights for full training set
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# Create final neural network using best parameters
mlp = MLPClassifier(
    hidden_layer_sizes=best_architecture,
    activation="tanh",
    solver="lbfgs",
    alpha=best_alpha,
    max_iter=1000,
    tol=0.001,
    random_state=42
)

# Train final neural network
mlp.fit(
    X_train,
    y_train,
    sample_weight=sample_weights
)

# Predict validation labels
mlp_pred = mlp.predict(X_val)

# Calculate validation probabilities
mlp_prob = mlp.predict_proba(X_val)[:, 1]

# Predict training labels
train_pred = mlp.predict(X_train)

# Display dataset information
print("\n----- Dataset Information -----")
print("Total samples:", len(df))
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# Display neural network architecture
print("\n----- Neural Network Architecture -----")
print("Input features:", X_train.shape[1])
print("Hidden layers:", mlp.hidden_layer_sizes)
print("Activation:", mlp.activation)
print("Optimizer:", mlp.solver)
print("Regularization:", mlp.alpha)
print("Class balancing: Enabled")
print("Training iterations:", mlp.n_iter_)
print("Final training loss:", round(mlp.loss_, 4))

# Display training performance
print("\n----- Training Results -----")

print("Accuracy:", round(
    accuracy_score(y_train, train_pred), 4))

print("F1 Score:", round(
    f1_score(y_train, train_pred, zero_division=0), 4))

# Display validation performance
print("\n----- Neural Network Results -----")

print("Accuracy:", round(
    accuracy_score(y_val, mlp_pred), 4))

print("Precision:", round(
    precision_score(y_val, mlp_pred, zero_division=0), 4))

print("Recall:", round(
    recall_score(y_val, mlp_pred, zero_division=0), 4))

print("F1 Score:", round(
    f1_score(y_val, mlp_pred, zero_division=0), 4))

print("ROC-AUC:", round(
    roc_auc_score(y_val, mlp_prob), 4))