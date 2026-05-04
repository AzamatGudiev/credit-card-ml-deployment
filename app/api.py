import json
import logging
import os
import random
from datetime import datetime

from flask import Flask, jsonify, request

from app.model_handler import predict, FEATURE_COLS

app = Flask(__name__)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
)
logger = logging.getLogger(__name__)

AB_RATIO = float(os.getenv('AB_RATIO', '0.5'))


def _select_version(requested) -> str:
    if requested in ('v1', 'v2'):
        return requested
    return 'v2' if random.random() < AB_RATIO else 'v1'


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'timestamp': datetime.utcnow().isoformat()}), 200


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'error': 'Request body must be JSON'}), 400

    version = _select_version(data.get('model_version'))

    try:
        result = predict(data, version=version)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 500

    log_entry = {
        'timestamp': datetime.utcnow().isoformat(),
        'model_version': version,
        'input': {k: data[k] for k in FEATURE_COLS if k in data},
        'output': result,
    }
    logger.info(json.dumps(log_entry))

    return jsonify(result), 200


@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    data = request.get_json(silent=True)
    if not data or 'instances' not in data:
        return jsonify({'error': 'Expected {"instances": [...]}'}), 400

    version = _select_version(data.get('model_version'))
    results = []
    for instance in data['instances']:
        try:
            results.append(predict(instance, version=version))
        except ValueError as e:
            results.append({'error': str(e)})

    return jsonify({'predictions': results, 'model_version': version}), 200


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
