# Foundations of Artificial Intelligence – Final Project

**Course:** CS5100 – Foundations of Artificial Intelligence  
**Student:** Yash Sanjay Wakde

## Project Overview

This project uses machine learning to identify students who are at risk of failing a course. A student is classified as at risk if their final grade (`G3`) is below 10 out of 20.

Phase 1 focuses on data analysis, preprocessing, Gradient Boosting, and a Random Forest implemented from scratch. Phase 2 evaluates these models on the full dataset and extends the project using feature selection, stacking, and a neural network.

## Project Instructions

The original course instructions are available in the `docs/` directory:

- [Phase 1 Instructions](docs/Phase1_Instructions.md)
- [Phase 1 FAQs](docs/Phase1_FAQs.md)
- [CS5100 Phase 2 Instructions](docs/CS5100%20Phase%202%20Instructions.md)

## Dataset and Preprocessing

The project uses the UCI Student Performance dataset. The mini dataset contains 39 student records, and the full mathematics dataset contains 395 records.

For Phase 2, the full dataset is divided into 276 training samples and 119 validation samples using a stratified 70/30 split with `random_state=42`.

The target is created from `G3`, and `G1`, `G2`, `G3`, and any existing `at_risk` column are excluded from the input features to prevent target leakage. Numeric features are processed using median imputation and Min-Max scaling. Categorical features are processed using most-frequent imputation and one-hot encoding. Preprocessing is fitted on training data only, including separately within cross-validation folds where applicable.

## Phase 1 

The Phase 1 implementation is located in `student_project/student_project.py` and includes:

- Data loading, summary statistics, and correlation analysis.
- Data preprocessing.
- Gradient Boosting classifier.
- Decision Tree and Random Forest implementations from scratch.

The Phase 2 baseline evaluation uses both classifiers on the full dataset before applying any extensions.

## Phase 2 

### 1. Feature Selection

Mutual information is used with `SelectKBest` to select the 15 highest-ranked encoded features. This reduces the number of features from 56 to 15, a reduction of 73.21%. Gradient Boosting and Random Forest are evaluated using the selected features.

**Implementation:** `phase2/feature_selection.py`

### 2. Stacking Ensemble

The stacking ensemble combines three base classifiers: Gradient Boosting, Random Forest from scratch, and Logistic Regression. Five-fold stratified cross-validation is used to generate out-of-fold prediction scores for training a Logistic Regression meta-classifier. Class balancing is applied to the meta-classifier to improve detection of at-risk students. The base models are then retrained using the full training split for final validation.

**Implementation:** `phase2/stacking.py`

### 3. Neural Network

A Multi-Layer Perceptron (MLP) is implemented using scikit-learn. Network size and L2 regularization are selected using five-fold stratified cross-validation on the training split, based on mean F1 score. Balanced sample weights are used during training.

The final selected configuration is:

| Parameter | Value |
| --- | --- |
| Input features | 56 |
| Hidden layers | 1 |
| Hidden neurons | 4 |
| Hidden activation | Tanh |
| Output activation | Sigmoid |
| Optimizer | LBFGS |
| L2 regularization (alpha) | 10.0 |
| Maximum iterations | 1000 |
| Convergence tolerance | 0.001 |
| Random state | 42 |
| Mean cross-validation F1 | 0.5085 |

**Implementation:** `phase2/neural_network.py`

## Installation

The project was developed using Python 3.10.12 on Ubuntu. Run the following commands from the project root directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements file contains the package versions used during development.

## Running the Project

Run all commands from the project root directory with the virtual environment activated.

### Phase 1 – Mini Dataset Evaluation

```bash
python evaluate_baseline.py
```

### Phase 2 – Full Dataset Baseline

```bash
python evaluate_full.py
```

### Phase 2 – Feature Selection

```bash
python -m phase2.feature_selection
```

### Phase 2 – Stacking Ensemble

```bash
python -m phase2.stacking
```

### Phase 2 – Neural Network

```bash
python -m phase2.neural_network
```

### Generate Performance Figures

```bash
python -m phase2.plot_results
```

The plotting script uses the recorded final experimental metrics and saves six figures in `phase2/figures/`. If evaluation results change, update the recorded plotting values accordingly.

### Run Phase 1 Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_phase_1.py -v
```

Disabling external pytest plugin autoload avoids conflicts with unrelated ROS 2 plugins in the development environment. All 18 Phase 1 tests passed during local verification.

## Final Validation Results

The following results were recorded on the same 119-student validation split. The positive class is `at_risk=1`.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting (Baseline) | 0.6807 | 0.5200 | 0.3333 | 0.4062 | 0.6747 |
| Random Forest (Baseline) | 0.6975 | 0.5556 | 0.3846 | 0.4545 | 0.6433 |
| Gradient Boosting + Feature Selection | 0.7059 | 0.5769 | 0.3846 | 0.4615 | **0.6798** |
| Random Forest + Feature Selection | **0.7227** | **0.6000** | 0.4615 | 0.5217 | 0.6671 |
| Stacking Ensemble | 0.6639 | 0.4898 | **0.6154** | **0.5455** | 0.6724 |
| Neural Network | 0.6134 | 0.4364 | **0.6154** | 0.5106 | 0.6587 |

Feature selection improved all five recorded metrics for both baseline classifiers. Stacking achieved the highest F1 score, and both stacking and the neural network correctly identified 24 of the 39 at-risk students. Random Forest with feature selection achieved the highest accuracy and precision.

## Performance Figures

| Figure | Description |
| --- | --- |
| [Feature reduction](phase2/figures/feature_reduction.png) | Number of features before and after selection. |
| [Feature selection performance](phase2/figures/feature_selection_performance.png) | Baseline classifiers compared with feature-selected classifiers. |
| [Stacking performance](phase2/figures/stacking_performance.png) | Stacking compared with the two baseline classifiers. |
| [Neural network performance](phase2/figures/neural_network_performance.png) | Neural network compared with the two baseline classifiers. |
| [Overall performance](phase2/figures/overall_performance.png) | Comparison of all six final model configurations. |
| [At-risk student detection](phase2/figures/at_risk_detection.png) | Number of correctly identified at-risk students by model. |

## Project Structure

```text
IntroAI-Final-Project/
├── datasets/
│   ├── student-mat.csv
│   ├── student-mat-mini.csv
│   └── student.txt
├── docs/
├── student_project/
│   ├── __init__.py
│   └── student_project.py
├── tests/
│   ├── conftest.py
│   └── test_phase_1.py
├── phase2/
│   ├── __init__.py
│   ├── feature_selection.py
│   ├── stacking.py
│   ├── neural_network.py
│   ├── plot_results.py
│   ├── figures/
│   │   └── Six final performance figures
│   └── results/
│       ├── baseline_results.txt
│       ├── feature_selection_results.txt
│       ├── stacking_results.txt
│       └── neural_network_results.txt
├── evaluate_baseline.py
├── evaluate_full.py
├── evaluation_results.txt
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

The dataset is relatively small and the classes are imbalanced. Model configurations were explored during development, and the same external validation split was examined more than once. Therefore, the recorded results are exploratory validation results, not independent test results. Higher recall for the stacking and neural network models comes at the cost of lower precision and accuracy compared with some of the tree-based models. Further evaluation with repeated or nested cross-validation would help assess generalization.