# Customer Churn Prediction

Predicting which telecom customers are likely to leave, using Logistic Regression and Random Forest. Because churners are the minority class, both models use class weighting to catch more of them (higher recall).

## Dataset

- **File:** `data/synthetic_customer_churn_100k.csv`
- **Source:** Kaggle ( https://www.kaggle.com/datasets/dhrubangtalukdar/telco-customer-churn-data )
- **Type:** **Synthetic data**, not real customer records. Findings show the workflow and the patterns inside this dataset, not real-world telecom behaviour.
- **Size:** 100,000 customers, 9 columns
- **Target:** `Churn` (Yes / No). About 33% of customers churn.
- **Columns:** CustomerID, Age, Gender, Tenure, MonthlyCharges, Contract, PaymentMethod, TotalCharges, Churn

## Project Objectives

1. Predict which customers are likely to churn.
2. Use EDA to understand the factors linked to churn.
3. Compare Logistic Regression and Random Forest.
4. Evaluate with accuracy, precision, recall, F1 and confusion matrices.
5. Turn the findings into actions the business can take.

## Data Preprocessing

- **Quality checks:** shape, data types, missing values and duplicates. No missing values or duplicates.
- **Cleaning:** removed 265 rows (0.27%) with negative `TotalCharges`, because a bill cannot be negative. 99,735 rows remain.
- **Encoding:** `Gender`, `Contract`, `PaymentMethod` and `Churn` converted to numbers with label encoding.
- **Identifier:** `CustomerID` dropped.
- **Split:** 80% train (79,788 rows) and 20% test (19,947 rows), stratified so both parts have the same churn rate.
- **Scaling:** `StandardScaler` for Logistic Regression only, fit on training data only to avoid data leakage. Random Forest uses unscaled data.

## Exploratory Data Analysis

The notebook has 7 plots:

1. Churn distribution (about 1 in 3 customers churn)
2. Monthly charges by churn (boxplot)
3. Tenure by churn (boxplot)
4. Gender vs churn
5. Churn rate by contract type
6. Payment method vs churn
7. Correlation heatmap of numeric features

Findings:

- **Contract type is the clearest driver.** Month-to-month customers churn at about 46.6%, one-year and two-year customers at about 17%. One year and two year are nearly the same.
- **Churned customers tend to have shorter tenure and higher monthly charges.**
- **Gender and payment method show no visible effect.** Churn is about 33% in every group.
- **TotalCharges** is largely Tenure x MonthlyCharges, so it is closely related to both (see heatmap).

## Models

- **Logistic Regression:** simple model on scaled features.
- **Random Forest:** 200 trees on unscaled features.
- **Imbalance handling:** both use `class_weight='balanced'`, so a missed churner counts about twice as much as a false alarm.

No hyperparameter tuning or cross-validation was done.

## Results (20% test set)

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|---|
| Always predict "No churn" (baseline) | 66.93% | - | 0.000 | - |
| Logistic Regression (balanced) | 68.21% | 0.514 | 0.708 | 0.596 |
| Random Forest (balanced) | 72.11% | 0.572 | 0.621 | 0.596 |

- **Accuracy:** how often the model is right overall.
- **Precision:** when the model predicts churn, how often it is correct.
- **Recall:** of the customers who really churned, how many the model caught.

Confusion matrices (rows = actual, columns = predicted):

- Logistic Regression: caught 4,669 of 6,597 churners, with 4,413 false alarms.
- Random Forest: caught 4,096 of 6,597 churners, with 3,062 false alarms.

## What Drives Churn

- **Random Forest feature importance (top 3):** MonthlyCharges (0.29), TotalCharges (0.22), Tenure (0.18). Contract is 5th (0.13).
- **Logistic Regression coefficients:** Contract (-0.80) and Tenure (-0.70) lower churn, MonthlyCharges (+0.50) raises it.
- The two models rank features differently, but both agree that monthly charges and tenure matter. Contract matters most in Logistic Regression and in the EDA churn rates.

## Conclusions

- With class weighting, Logistic Regression catches about 71% of churners and Random Forest about 62%. Both are well above the baseline, which catches none.
- Logistic Regression has higher recall but lower accuracy and precision. Random Forest is more balanced. Which one is better depends on how costly a missed churner is compared to an unneeded retention offer.
- Month-to-month contracts, short tenure and high monthly charges go with more churn.
- **Business actions:** offer discounts or incentives to move month-to-month customers to longer contracts, and run retention offers for new customers and high-bill customers.

## Limitations

- The data is synthetic.
- Results show correlation, not causation.
- Categorical columns are label-encoded, and there is no cross-validation or hyperparameter tuning.
- Next steps: one-hot encoding, cross-validation, threshold tuning and ROC-AUC comparison.