# src/config.py

# Paths
DATA_DIR = "data/"
DATA_FILE = DATA_DIR + "telco_churn.csv"

MODEL_DIR = "model/"
MODEL_FILE = MODEL_DIR + "churn_model_pipeline.pkl"

# Columns
TARGET_COL = "Churn"
DROP_COLS = ["customerID"]

CATEGORICAL_COLS = ['gender', 'SeniorCitizen', 'Partner', 'Dependents',
                    'PhoneService', 'MultipleLines', 'InternetService',
                    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies',
                    'Contract', 'PaperlessBilling', 'PaymentMethod']

NUMERIC_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']

# XGBoost Hyperparameters
XGB_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.1,
    "max_depth": 5,
    "random_state": 42
}

# SMOTE Settings
SMOTE_K_NEIGHBORS = 5

# Classification threshold
CHURN_THRESHOLD = 0.3
