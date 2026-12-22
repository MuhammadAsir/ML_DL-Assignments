# Problem Set 02: Bank Marketing Prediction Using Logistic Regression

## 1. Introduction

The objective of this project is to develop a Machine Learning model that predicts whether a bank customer will subscribe to a term deposit or not based on their demographics, account details, and banking behaviour.

For this task, I used the Bank Marketing Dataset and implemented Logistic Regression as a binary classification algorithm.

## 2. Dataset Description

- **Dataset:** Bank Marketing Dataset
- **Total Records:** 45,211
- **Total Attributes:** 17
- **Target Variable:** `y`
- **Target Classes:** `yes` and `no`

The dataset contains customer information such as age, job, marital status, education, balance, housing loan, personal loan, contact details, and previous campaign information.

## 3. Approach

I followed a step-by-step Machine Learning approach to solve this classification problem.

The main steps were:

1. Load and explore the dataset.
2. Check missing values and duplicate records.
3. Perform Exploratory Data Analysis (EDA).
4. Separate input features and target variable.
5. Convert target labels into numerical values.
6. Split the dataset into training and testing sets.
7. Encode categorical features.
8. Scale numerical features.
9. Train Logistic Regression models.
10. Compare model performance and select the final model.

## 4. Methodology

### Data Exploration

The dataset was explored to understand its structure, data types, and target distribution.

- No missing values were found.
- No duplicate records were found.
- The dataset contained 7 numerical columns and 10 categorical columns, including the target variable.

### Data Preprocessing

- **Feature Separation:** Separated independent features (X) and dependent target (y).
- **Target Encoding:** Converted `no` into 0 and `yes` into 1.
- **Train-Test Split:** Divided the dataset into 80% training data and 20% testing data using stratified sampling.
- **One-Hot Encoding:** Converted categorical features into numerical representations.
- **StandardScaler:** Standardized numerical features.

### Model Training

I trained two Logistic Regression models:

1. Logistic Regression without class weighting.
2. Logistic Regression with `class_weight='balanced'`.

Class weighting was introduced to address the imbalance in the target variable, where the number of customers who did not subscribe was significantly higher than those who subscribed.

## 5. Model Evaluation and Findings

Both models were evaluated using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.

### Model Comparison

| Metric (Yes Class) | Without Class Weight | With Class Weight |
|---|---:|---:|
| Accuracy | 90% | 85% |
| Precision | 64% | 42% |
| Recall | 35% | 81% |
| F1-score | 45% | 55% |

### Final Model: Balanced Logistic Regression

The model with `class_weight='balanced'` was selected as the final model.

Its evaluation results were:

| Evaluation Metric | Score |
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

### Findings

The model without class weighting achieved higher accuracy but had lower recall for the positive class.

After applying class weighting, the recall for customers who subscribed increased from 35% to 81%.

This means the balanced model was able to identify more potential subscribers, although it also produced more false positive predictions.

The ROC-AUC score of 0.908 indicates that the model has good ability to distinguish between the two classes.

## 6. Conclusion

In this project, I used Logistic Regression to predict whether a bank customer would subscribe to a term deposit or not.

After exploring and preprocessing the dataset, I trained two Logistic Regression models and compared their performance.

The model with class weighting achieved 85% accuracy, 81% recall for the positive class, and a ROC-AUC score of 0.908.

Although its accuracy was slightly lower, it performed better in identifying potential subscribers. Therefore, I selected the balanced Logistic Regression model as the final model for this problem.

## 7. Tools and Technologies

- Python
- Google Colab
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 8. Project Files

- `Bank_Marketing_Logistic_Regression.ipynb` — Contains the complete implementation, data analysis, model training, and evaluation.
- `README.md` — Contains the project overview, approach, methodology, and findings.
