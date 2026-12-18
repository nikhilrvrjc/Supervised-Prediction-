# Week 03 – Supervised Prediction Comparison

## Objective

Implement and compare supervised machine learning algorithms for classification and regression using Python and scikit-learn.

## Implementation Plan

- Load the original Iris and Diabetes datasets for the walkthrough.
- Use the Wine dataset for independent classification.
- Create synthetic delivery distance and delivery time data for regression.
- Split datasets into development and held-out test sets.
- Compare models using five-fold cross-validation.
- Evaluate the selected models on held-out examples.
- Perform boundary testing and document agit initctual results.

## Data Provenance

- Classification: Built-in scikit-learn Wine dataset containing 178 samples, 13 numerical features and three categories.
- Regression: Self-created synthetic dataset containing 20 delivery distances and corresponding delivery times.
- Walkthrough: Built-in Iris and Diabetes datasets supplied in the lesson.

## Features and Targets

| Task | Features | Target |
|---|---|---|
| Classification | 13 wine measurements | Wine category |
| Regression | Delivery distance in km | Delivery time in minutes |

Classification predicts a discrete category, whereas regression predicts a continuous numerical value.

## Algorithms Used

### Classification

- Dummy Classifier
- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine

### Regression

- Dummy Regressor
- Linear Regression
- Polynomial Regression

## Classification Results

Development samples: 142  
Held-out samples: 36

| Model | Validation Macro F1 |
|---|---:|
| Dummy Classifier | 0.1909 |
| Logistic Regression | 0.9796 |
| KNN (k=3) | 0.9387 |
| KNN (k=5) | 0.9512 |
| KNN (k=7) | 0.9579 |
| SVM | 0.9865 |

Selected model: SVM

- Test accuracy: 97.22%
- Test Macro F1: 0.9710
- Correct predictions: 35 out of 36

## Regression Results

Development samples: 16  
Held-out samples: 4

| Model | Validation MAE |
|---|---:|
| Dummy Regressor | 23.2897 |
| Linear Regression | 4.2881 |
| Polynomial Degree 2 | 0.8101 |
| Polynomial Degree 3 | 0.5802 |

Selected model: Polynomial Degree 3

- Test MAE: 0.8211 minutes
- Test RMSE: 0.9884 minutes
- R² Score: 0.9993

## Controlled Variation

Increasing KNN neighbors from 3 to 7 improved validation Macro F1 from 0.9387 to 0.9579.

Increasing polynomial degree from 2 to 3 reduced validation MAE from 0.8101 to 0.5802 minutes.

Parameter comparisons were performed using development data only.

## Testing Report

| Case | Description | Result |
|---|---|---|
| TC01 | Classification prediction shape | PASS |
| TC02 | Single classification sample | PASS |
| TC03 | Empty classification input | PASS |
| TC04 | Regression prediction shape | PASS |
| TC05 | Single numeric prediction | PASS |
| TC06 | Duplicate input consistency | PASS |
| TC07 | Incorrect input dimensions | PASS |

Total tests: 7  
Passed: 7  
Failed: 0

## Key Observations

- SVM achieved the highest classification validation score.
- One class_2 sample was incorrectly classified as class_1.
- Polynomial regression captured the curved relationship in the synthetic delivery dataset.
- Empty inputs and incorrect input dimensions raised ValueError as expected.
- Duplicate inputs produced identical regression predictions.

## Limitations

The Wine dataset is small and does not establish performance on unrelated classification problems.

The delivery dataset contains only 20 fictional samples and does not account for traffic, weather or other real-world conditions. The high R² score should not be interpreted as evidence of real-world delivery prediction accuracy.

## Dependencies

- Python 3
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

Package versions are documented in requirements.txt.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Execution

```powershell
python walkthrough/walkthrough.py
python classification.py
python regression.py
python test_models.py
```

## Generated Outputs

- outputs/walkthrough_results.txt
- outputs/classification_results.txt
- outputs/regression_results.txt
- outputs/regression_plot.png
- outputs/test_report.txt

A successful execution displays model comparison metrics, generates the regression graph and reports the test results.

## Conclusion

The assignment demonstrates supervised learning, model comparison, cross-validation, held-out evaluation, controlled parameter variation and boundary testing using reproducible Python experiments.
