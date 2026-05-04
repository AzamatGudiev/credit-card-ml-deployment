import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from app.api import app

SAMPLE = {
    'LIMIT_BAL': 20000, 'SEX': 2, 'EDUCATION': 2, 'MARRIAGE': 1, 'AGE': 24,
    'PAY_0': 2, 'PAY_2': 2, 'PAY_3': -1, 'PAY_4': -1, 'PAY_5': -2, 'PAY_6': -2,
    'BILL_AMT1': 3913, 'BILL_AMT2': 3102, 'BILL_AMT3': 689,
    'BILL_AMT4': 0, 'BILL_AMT5': 0, 'BILL_AMT6': 0,
    'PAY_AMT1': 0, 'PAY_AMT2': 689, 'PAY_AMT3': 0,
    'PAY_AMT4': 0, 'PAY_AMT5': 0, 'PAY_AMT6': 0,
}


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as c:
        yield c


def test_health(client):
    resp = client.get('/health')
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['status'] == 'healthy'


def test_predict_v1(client):
    payload = {**SAMPLE, 'model_version': 'v1'}
    resp = client.post('/predict', json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert 'prediction' in data
    assert 'probability' in data
    assert data['model_version'] == 'v1'
    assert data['prediction'] in (0, 1)
    assert 0.0 <= data['probability'] <= 1.0


def test_predict_v2(client):
    payload = {**SAMPLE, 'model_version': 'v2'}
    resp = client.post('/predict', json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data['model_version'] == 'v2'


def test_predict_missing_feature(client):
    incomplete = {'LIMIT_BAL': 20000, 'model_version': 'v1'}
    resp = client.post('/predict', json=incomplete)
    assert resp.status_code == 400
    assert 'error' in resp.get_json()


def test_predict_no_body(client):
    resp = client.post('/predict', data='not json', content_type='text/plain')
    assert resp.status_code == 400


def test_batch_predict(client):
    payload = {'instances': [SAMPLE, SAMPLE], 'model_version': 'v1'}
    resp = client.post('/predict/batch', json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data['predictions']) == 2
