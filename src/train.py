# src/train.py

import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib

from src import config, preprocess

def train_pipeline(test_size=0.2):
    # Load and clean data
    df = preprocess.load_data(config.DATA_FILE)
    df = preprocess.initial_cleaning(df)

    # Split features and target
    X = df[config.CATEGORICAL_COLS + config.NUMERIC_COLS]
    y = df[config.TARGET_COL]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=config.XGB_PARAMS["random_state"], stratify=y
    )

    # Preprocess training data
    X_train_transformed, preprocessor = preprocess.preprocess_features(X_train, fit_encoder=True)

    # Apply SMOTE AFTER preprocessing
    smote = SMOTE(k_neighbors=config.SMOTE_K_NEIGHBORS, random_state=config.XGB_PARAMS["random_state"])
    X_train_res, y_train_res = smote.fit_resample(X_train_transformed, y_train)

    # Train XGBoost
    scale = y_train.value_counts()[0] / y_train.value_counts()[1]
    model = XGBClassifier(**config.XGB_PARAMS, scale_pos_weight=scale, eval_metric='logloss')
    model.fit(X_train_res, y_train_res)

    # Save pipeline
    joblib.dump((preprocessor, model), config.MODEL_FILE)
    print(f"Pipeline saved to {config.MODEL_FILE}")

    # Preprocess test set
    X_test_transformed = preprocess.preprocess_features(X_test, fit_encoder=False, encoder=preprocessor)
    
    # Evaluate
    y_pred = model.predict(X_test_transformed)
    y_proba = model.predict_proba(X_test_transformed)[:,1]

    print("\nTest Set Metrics:")
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))

    return model, preprocessor

if __name__ == "__main__":
    train_pipeline()
