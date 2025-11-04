# src/preprocess.py

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from src import config

def load_data(path):
    df = pd.read_csv(path)
    return df

def initial_cleaning(df):
    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(" ", pd.NA), errors='coerce')
    
    # Convert SeniorCitizen to object
    df['SeniorCitizen'] = df['SeniorCitizen'].astype('object')
    
    # Map Churn to 0/1
    if config.TARGET_COL in df.columns:
        df[config.TARGET_COL] = df[config.TARGET_COL].map({'Yes': 1, 'No': 0}).astype('int')
    
    # Drop customerID if present
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    
    return df

def preprocess_features(df, fit_encoder=False, encoder=None):
    """
    Returns preprocessed features and fitted encoder if fit_encoder=True
    """
    X = df[config.CATEGORICAL_COLS + config.NUMERIC_COLS]

    if fit_encoder:
        numeric_transformer = SimpleImputer(strategy='median')
        preprocessor = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(drop='first', sparse_output=False), config.CATEGORICAL_COLS),
                ('num', numeric_transformer, config.NUMERIC_COLS)
            ]
        )
        X_transformed = preprocessor.fit_transform(X)
        return X_transformed, preprocessor
    else:
        X_transformed = encoder.transform(X)
        return X_transformed
