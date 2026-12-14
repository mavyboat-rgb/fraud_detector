# Fraud Detection System

## Project Overview

This project focuses on developing a machine learning-based fraud detection system to identify potentially fraudulent financial transactions. The goal is to build a classification model that can distinguish between legitimate and fraudulent transactions using transaction details, customer behaviour, device information, and transaction history.

The project also includes an interactive Streamlit application that allows users to provide transaction details and obtain fraud predictions from the trained model.

## Problem Statement

Financial fraud poses a significant challenge to financial institutions and digital payment platforms. Traditional approaches that rely entirely on predefined rules may struggle to identify changing patterns in fraudulent activities.

This project explores how machine learning can be used to analyse transaction patterns and identify suspicious activities, supporting faster and more data-driven fraud detection.

## Project Objectives

- Explore and understand transaction data through exploratory data analysis (EDA).
- Identify patterns and characteristics associated with fraudulent transactions.
- Engineer features that capture customer transaction behaviour and historical patterns.
- Develop and evaluate multiple classification models.
- Address class imbalance during model training.
- Build an interactive Streamlit application for fraud prediction.

## Dataset Description

The dataset contains financial transaction records with information about transaction amounts, transaction types, account balances, transaction channels, device types, locations, merchant categories, and customer segments.

The target variable is:

| Column | Description |
|---|---|
| `is_fraud` | Indicates whether a transaction is fraudulent (1) or legitimate (0). |

Other relevant original features include:

- `transaction_amount`
- `transaction_type`
- `account_balance`
- `transaction_date`
- `channel`
- `device_type`
- `location`
- `merchant_category`
- `customer_segment`
- `risk_score`

## Data Preprocessing and Feature Engineering

Feature engineering was performed to extract additional information from transaction records, particularly customer transaction behaviour and transaction timing.

The engineered features include:

| Feature | Description |
|---|---|
| `customer_txn_count` | Number of previous transactions made by a customer. |
| `amount_ratio` | Ratio of the current transaction amount to the customer's historical average transaction amount. |
| `days_since_last_visit` | Number of days since the customer's previous transaction. |
| `is_first_txn` | Indicates whether the transaction is the customer's first recorded transaction. |
| `txn_day_of_week` | Day of the week on which the transaction occurred. |
| `is_weekend` | Indicates whether the transaction occurred on a weekend. |
| `txn_day_of_month` | Day of the month on which the transaction occurred. |
| `is_month_end` | Indicates whether the transaction occurred on or after the 28th day of the month. |
| `is_new_max` | Indicates whether the current transaction amount exceeds the customer's previous maximum transaction amount. |

Historical customer features were calculated using previous transactions to avoid using future transaction information when generating behavioural features.

Missing values resulting from historical feature calculations were handled appropriately.

## Model Development

The project follows a machine learning classification workflow:

1. Feature engineering and selection.
2. Identification of numerical and categorical features.
3. Preprocessing of numerical and categorical variables.
4. Chronological splitting of the dataset into training and testing sets.
5. Handling class imbalance during model training.
6. Training and evaluation of classification models.

Numerical features are scaled where required, while categorical features are transformed using One-Hot Encoding.

SMOTE is used within the training pipeline to address class imbalance. It is applied during model training rather than to the test dataset.

## Model Evaluation

The models are evaluated using classification metrics, including:

- **Accuracy:** Overall proportion of correctly classified transactions.
- **Precision:** Proportion of transactions predicted as fraudulent that are actually fraudulent.
- **Recall:** Proportion of actual fraudulent transactions correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Shows the number of correct and incorrect predictions for each class.

For fraud detection, particular attention is given to recall and precision because failing to identify fraudulent transactions and incorrectly flagging legitimate transactions both have important consequences.

## Streamlit Application

An interactive web application was developed using Streamlit to demonstrate the trained fraud detection model.

The application provides functionality for:

- Entering transaction details.
- Providing customer transaction behaviour information.
- Predicting whether a transaction is potentially fraudulent or legitimate.
- Exploring transaction data through interactive dashboard visualisations.

The dashboard includes visual summaries of transaction types and transaction channels.

## Technologies Used

- **Python** – Programming language.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical computing.
- **Matplotlib** – Data visualisation.
- **Seaborn** – Exploratory data visualisation.
- **Scikit-learn** – Machine learning and preprocessing.
- **Imbalanced-learn** – Handling class imbalance using SMOTE.
- **Streamlit** – Building the interactive web application.
- **Jupyter Notebook / VS Code** – Development environment.

## Project Structure

```text
fraud-detection/

├── original_dataset.xlsx
├── additional_dataset.xlsx
├── fraud_detection_model.ipynb
├── new_fraud_detection_model.ipynb
├── fraud_detection_model.pkl
├── deployapp.py
├── requirements.txt
└── README.md