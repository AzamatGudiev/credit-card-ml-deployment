import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

DATA_PATH = '../UCI_Credit_Card.csv'

FEATURE_COLS = [
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
]
TARGET = 'default.payment.next.month'

df = pd.read_csv(DATA_PATH)
X = df[FEATURE_COLS]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# v1 — Logistic Regression
pipeline_v1 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')),
])
pipeline_v1.fit(X_train, y_train)
y_pred_v1 = pipeline_v1.predict(X_test)
y_prob_v1 = pipeline_v1.predict_proba(X_test)[:, 1]
print('=== Model v1: Logistic Regression ===')
print(classification_report(y_test, y_pred_v1))
print(f'ROC-AUC: {roc_auc_score(y_test, y_prob_v1):.4f}')
joblib.dump(pipeline_v1, 'model_v1.pkl')
print('Saved model_v1.pkl')

# v2 — Random Forest
pipeline_v2 = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced', n_jobs=-1)),
])
pipeline_v2.fit(X_train, y_train)
y_pred_v2 = pipeline_v2.predict(X_test)
y_prob_v2 = pipeline_v2.predict_proba(X_test)[:, 1]
print('\n=== Model v2: Random Forest ===')
print(classification_report(y_test, y_pred_v2))
print(f'ROC-AUC: {roc_auc_score(y_test, y_prob_v2):.4f}')
joblib.dump(pipeline_v2, 'model_v2.pkl')
print('Saved model_v2.pkl')
