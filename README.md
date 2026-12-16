# Telco Customer Churn Prediction

A machine learning project that predicts whether a telecom customer is likely to churn. The project compares Logistic Regression and Random Forest using a synthetic dataset.

## Dataset

- **Source:** [Telco Customer Churn Data - Kaggle](https://www.kaggle.com/datasets/dhrubangtalukdar/telco-customer-churn-data)
- **File:** `data/synthetic_customer_churn_100k.csv`
- **Size:** 100,000 rows and 9 columns
- **Target:** `Churn` (`Yes` / `No`)
- **Data type:** Synthetic. Results describe patterns in this dataset and should not be interpreted as real-world telecom behaviour.

Columns: `CustomerID`, `Age`, `Gender`, `Tenure`, `MonthlyCharges`, `Contract`, `PaymentMethod`, `TotalCharges`, and `Churn`.

## Project Workflow

1. Load the dataset and inspect its structure.
2. Check missing values, duplicate rows, and summary statistics.
3. Remove records with negative `TotalCharges`.
4. Explore churn distribution and relationships between churn, customer tenure, charges, contract type, payment method, and gender.
5. Exclude `CustomerID` from model features because it is an identifier.
6. Split the data into training and test sets using stratification.
7. Use one-hot encoding for categorical predictors.
8. Scale numeric features for Logistic Regression. Random Forest uses unscaled numeric features.
9. Train and compare Logistic Regression and Random Forest using class weighting.
10. Evaluate the models using accuracy, churn precision, churn recall, F1-score, and confusion matrices.

## Models

- **Logistic Regression:** A baseline classification model. Numeric features are standardised and categorical features are one-hot encoded.
- **Random Forest:** An ensemble of 200 decision trees. Numeric features are not scaled; categorical features are one-hot encoded.
- **Class imbalance:** Both models use `class_weight='balanced'` to give additional weight to the minority churn class.

All preprocessing is performed within scikit-learn pipelines. This ensures that transformations are fitted on the training data and then applied to the test data.

## Evaluation

The notebook calculates model metrics when it is run. The majority-class baseline is also shown for comparison. Model selection should consider the business trade-off between missing a customer who will churn and incorrectly flagging a customer who will stay.

## Repository Structure

```text
Telco-Customer-Churn-Prediction/
├── data/
│   └── synthetic_customer_churn_100k.csv
├── telco_churn_prediction_cleaned.ipynb
├── README.md
└── requirements.txt
```

## Run the Project

1. Clone or download this repository.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Place `synthetic_customer_churn_100k.csv` inside the `data/` folder.
4. Open `telco_churn_prediction_cleaned.ipynb` in Jupyter Notebook or JupyterLab.
5. Run the notebook cells from top to bottom.

## Limitations

- The dataset is synthetic, not real customer data.
- The analysis identifies associations, not causal relationships.
- The evaluation uses one stratified train/test split. Cross-validation, hyperparameter tuning, and decision-threshold tuning are not included.
- Feature importance and model coefficients should be interpreted carefully, especially when features are correlated.
