# Bank Marketing Prediction Using Logistic Regression

## Project Overview

This project focuses on predicting whether a bank customer will subscribe to a term deposit or not using Logistic Regression.

The model uses customer demographics, account details, and previous marketing campaign information from the Bank Marketing Dataset.

## Problem Statement

A banking institution wants to identify potential customers who are likely to subscribe to a term deposit. The objective is to build a Machine Learning model using Logistic Regression to predict whether a customer will subscribe (`yes`) or not (`no`).

## Dataset Information

- **Dataset Name:** Bank Marketing Dataset
- **Total Records:** 45,211
- **Total Attributes:** 17
- **Target Variable:** `y`
- **Target Classes:** `yes` and `no`

The dataset contains information about customer demographics, banking details, and marketing campaigns.

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Workflow

1. Importing required libraries
2. Uploading and extracting the dataset
3. Loading and exploring the dataset
4. Checking missing values and duplicate records
5. Exploratory Data Analysis (EDA)
6. Separating features (X) and target (y)
7. Converting target labels into numerical values
8. Splitting the dataset into training and testing sets (80:20)
9. Applying One-Hot Encoding to categorical features
10. Applying StandardScaler to numerical features
11. Training Logistic Regression models
12. Comparing models with and without class weighting
13. Evaluating model performance

## Model Training and Comparison

Two Logistic Regression models were trained to compare their performance.

| Evaluation Metric | Without Class Weight | With Class Weight |
|---|---:|---:|
| Accuracy | 90% | 85% |
| Precision (Yes) | 64% | 42% |
| Recall (Yes) | 35% | 81% |
| F1-score (Yes) | 45% | 55% |

## Final Model Performance

The Logistic Regression model with `class_weight='balanced'` was selected as the final model.

| Metric | Score |
|---|---:|
| Accuracy | 85% |
| Precision (Yes) | 42% |
| Recall (Yes) | 81% |
| F1-score (Yes) | 55% |
| ROC-AUC | 0.908 |

### Confusion Matrix

| Actual / Predicted | No | Yes |
|---|---:|---:|
| No | 6786 | 1199 |
| Yes | 196 | 862 |

## Conclusion

In this project, Logistic Regression was used to predict whether a bank customer would subscribe to a term deposit or not.

The dataset was explored and preprocessed using One-Hot Encoding and StandardScaler. Two Logistic Regression models were trained to compare their performance.

The model with class weighting achieved 85% accuracy and 81% recall for the positive class. It also achieved a ROC-AUC score of 0.908.

Although the balanced model had lower accuracy, it identified more potential subscribers than the model without class weighting. Therefore, the balanced Logistic Regression model was selected as the final model.

## How to Run the Project

1. Clone or download this repository.
2. Open Google Colab.
3. Upload `Bank_Marketing_Logistic_Regression.ipynb`.
4. Upload the Bank Marketing dataset ZIP file when requested.
5. Run the notebook cells sequentially.

## Project Information

- **Project:** Problem Set 02
- **Domain:** Machine Learning
- **Task:** Binary Classification
- **Algorithm:** Logistic Regression
