# src/utils.py

import joblib
from src import config
from src.preprocess import preprocess_features

def load_pipeline():
    """
    Loads preprocessor + model pipeline
    """
    preprocessor, model = joblib.load(config.MODEL_FILE)
    return preprocessor, model

def predict(df):
    """
    Takes raw dataframe, preprocesses and predicts churn
    """
    preprocessor, model = load_pipeline()
    X_transformed = preprocess_features(df, fit_encoder=False, encoder=preprocessor)
    pred = model.predict(X_transformed)
    pred_proba = model.predict_proba(X_transformed)[:,1]
    return pred, pred_proba
