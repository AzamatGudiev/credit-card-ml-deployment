import joblib
import numpy as np
import os

FEATURE_COLS = [
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
]

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

_models = {}


def load_model(version: str = 'v1'):
    if version not in _models:
        path = os.path.join(MODELS_DIR, f'model_{version}.pkl')
        if not os.path.exists(path):
            raise FileNotFoundError(f'Model {version} not found at {path}')
        _models[version] = joblib.load(path)
    return _models[version]


def preprocess(data: dict) -> np.ndarray:
    missing = [f for f in FEATURE_COLS if f not in data]
    if missing:
        raise ValueError(f'Missing features: {missing}')
    features = np.array([[data[f] for f in FEATURE_COLS]], dtype=float)
    return features


def predict(data: dict, version: str = 'v1') -> dict:
    model = load_model(version)
    features = preprocess(data)
    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0][1])
    return {
        'prediction': prediction,
        'probability': round(probability, 4),
        'model_version': version,
    }
