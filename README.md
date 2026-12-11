# Foundations of Artificial Intelligence – Final Project

**Course:** CS5100 – Foundations of Artificial Intelligence  
**Student:** Yash Sanjay Wakde

## Overview

The goal of this project is to predict whether a student is at risk of failing a course. A student is considered at risk if the final grade (G3) is below 10 out of 20.

I used the UCI Student Performance dataset. Phase 1 uses the mini dataset (39 students), while Phase 2 uses the full mathematics dataset (395 students). For Phase 2, I used a stratified 70/30 training and validation split with `random_state=42`.

The grade columns G1, G2 and G3, along with any existing `at_risk` column, are excluded from the input features. Numerical features are scaled, categorical features are one-hot encoded, and preprocessing is fitted on training data only.

## Phase 1

The Phase 1 code is in `student_project/student_project.py`. It includes data analysis, preprocessing, Gradient Boosting, and Decision Tree and Random Forest implementations from scratch.

The original course instructions are in the `docs/` folder.

## Phase 2

I evaluated the Phase 1 models on the full dataset and added three extensions:

- **Feature Selection:** Used Mutual Information and SelectKBest to reduce 56 features to 15 and evaluated both baseline classifiers.
- **Stacking:** Combined Gradient Boosting, Random Forest and Logistic Regression using five-fold cross-validation and a balanced Logistic Regression meta-classifier.
- **Neural Network:** Used an MLPClassifier with five-fold cross-validation to select the network size and L2 regularization. The final model has one hidden layer with four neurons, tanh activation and balanced sample weights.

## Installation

Developed using Python 3.10.12 on Ubuntu. Run the following from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running the Project

```bash
# Phase 1 evaluation on mini dataset
python evaluate_baseline.py

# Phase 2 baseline on full dataset
python evaluate_full.py

# Phase 2 extensions
python -m phase2.feature_selection
python -m phase2.stacking
python -m phase2.neural_network

# Generate graphs from recorded results
python -m phase2.plot_results

# Run Phase 1 tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_phase_1.py -v
```

All 18 Phase 1 tests passed locally. Plugin autoload is disabled to avoid conflicts with ROS 2 plugins.

## Results

Results are based on the same validation set of 119 students.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.6807 | 0.5200 | 0.3333 | 0.4062 | 0.6747 |
| Random Forest | 0.6975 | 0.5556 | 0.3846 | 0.4545 | 0.6433 |
| GB + Feature Selection | 0.7059 | 0.5769 | 0.3846 | 0.4615 | **0.6798** |
| RF + Feature Selection | **0.7227** | **0.6000** | 0.4615 | 0.5217 | 0.6671 |
| Stacking | 0.6639 | 0.4898 | **0.6154** | **0.5455** | 0.6724 |
| Neural Network | 0.6134 | 0.4364 | **0.6154** | 0.5106 | 0.6587 |

Feature selection improved both baseline models. Random Forest with feature selection had the highest accuracy, while stacking had the highest F1 score. Stacking and the neural network both detected 24 out of 39 at-risk students.

## Project Structure

```text
IntroAI-Final-Project/
├── datasets/
├── docs/
├── student_project/
├── tests/
├── phase2/
│   ├── __init__.py
│   ├── feature_selection.py
│   ├── stacking.py
│   ├── neural_network.py
│   ├── plot_results.py
│   ├── figures/
│   └── results/
├── evaluate_baseline.py
├── evaluate_full.py
├── evaluation_results.txt
├── requirements.txt
├── README.md
└── .gitignore
```

The six performance graphs are in `phase2/figures/`, and the saved Phase 2 evaluation results are in `phase2/results/`.

## Limitations

The dataset is small and imbalanced. Since the same validation set was checked multiple times during development, these results should be treated as exploratory rather than independent test results. Stacking and the neural network improved recall compared with the baselines but had lower accuracy and precision.