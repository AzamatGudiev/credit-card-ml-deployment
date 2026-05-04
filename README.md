# Credit Card Default Prediction Service

ML-сервис для прогнозирования дефолта по кредитным картам с поддержкой A/B-тестирования.

---

## Структура проекта

```
ml_project/
├── app/
│   ├── __init__.py
│   ├── api.py              # Flask-приложение
│   └── model_handler.py    # Загрузка модели и препроцессинг
├── models/
│   ├── train_model.py      # Обучение моделей v1 и v2
│   ├── model_v1.pkl        # LogisticRegression
│   └── model_v2.pkl        # RandomForestClassifier
├── tests/
│   └── test_api.py
├── docker/
│   └── nginx.conf
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── ab_test_plan.md
└── README.md
```

---

## Модели

| Версия | Алгоритм | ROC-AUC | F1 (класс 1) |
|--------|----------|---------|--------------|
| v1 | LogisticRegression (balanced) | 0.7081 | 0.46 |
| v2 | RandomForestClassifier (balanced) | 0.7573 | 0.45 |

---

## Установка и запуск локально

```bash
# Создать виртуальное окружение
python3 -m venv venv
source venv/bin/activate

# Установить зависимости
pip install -r requirements.txt

# Запустить сервис
python -m app.api
```

Сервис будет доступен на `http://localhost:5000`.

---

## Запуск через Docker

```bash
# Собрать образ
docker build -t credit-default-service .

# Запустить контейнер
docker run -p 5000:5000 credit-default-service
```

### Docker Compose (с nginx)

```bash
docker-compose up --build
```

Сервис доступен на `http://localhost:80` (через nginx) или `http://localhost:5000` (напрямую).

---

## API

### GET /health

Проверка работоспособности сервиса.

```bash
curl http://localhost:5000/health
```

Ответ:
```json
{"status": "healthy", "timestamp": "2026-05-04T10:00:00"}
```

---

### POST /predict

Прогноз дефолта для одного клиента.

**Тело запроса (JSON):**

| Поле | Тип | Описание |
|------|-----|----------|
| LIMIT_BAL | float | Кредитный лимит (NT$) |
| SEX | int | 1=мужской, 2=женский |
| EDUCATION | int | 1=аспирантура, 2=университет, 3=школа, 4=другое |
| MARRIAGE | int | 1=женат/замужем, 2=одинок, 3=другое |
| AGE | int | Возраст в годах |
| PAY_0..PAY_6 | int | Статус оплаты (-1=вовремя, 1..9=задержка мес.) |
| BILL_AMT1..6 | float | Сумма счёта по месяцам (NT$) |
| PAY_AMT1..6 | float | Сумма оплаты по месяцам (NT$) |
| model_version | str | "v1" или "v2" (опционально, по умолч. A/B) |

**Пример запроса:**

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
    "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
    "BILL_AMT1": 3913, "BILL_AMT2": 3102, "BILL_AMT3": 689,
    "BILL_AMT4": 0, "BILL_AMT5": 0, "BILL_AMT6": 0,
    "PAY_AMT1": 0, "PAY_AMT2": 689, "PAY_AMT3": 0,
    "PAY_AMT4": 0, "PAY_AMT5": 0, "PAY_AMT6": 0,
    "model_version": "v1"
  }'
```

**Ответ:**
```json
{
  "prediction": 1,
  "probability": 0.6832,
  "model_version": "v1"
}
```

- `prediction`: 1 = дефолт ожидается, 0 = нет
- `probability`: вероятность дефолта от 0 до 1

---

### POST /predict/batch

Прогноз для нескольких клиентов.

```bash
curl -X POST http://localhost:5000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"instances": [{...}, {...}], "model_version": "v2"}'
```

---

## Тесты

```bash
pytest tests/test_api.py -v
```

---

## Логирование

Каждый запрос к `/predict` логируется в формате JSON:
```json
{
  "timestamp": "2026-05-04T10:00:00",
  "model_version": "v1",
  "input": {"LIMIT_BAL": 20000, ...},
  "output": {"prediction": 1, "probability": 0.68, "model_version": "v1"}
}
```

В production эти логи собираются через ELK-стек (Elasticsearch + Logstash + Kibana) для мониторинга качества модели в реальном времени.

---

## ONNX (обзор)

Для оптимизации инференса модель можно экспортировать в формат ONNX:

```python
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnx

initial_type = [('float_input', FloatTensorType([None, 23]))]
onnx_model = convert_sklearn(pipeline_v1, initial_types=initial_type)
with open('models/model_v1.onnx', 'wb') as f:
    f.write(onnx_model.SerializeToString())
```

ONNX Runtime даёт ускорение инференса в 2–5× по сравнению с sklearn, особенно при батч-обработке.

---

## uWSGI + NGINX (обзор)

В production Flask запускается через **uWSGI** (Python WSGI-сервер) за **NGINX** (reverse proxy):

- **uWSGI** обрабатывает Python-запросы с несколькими воркерами, управляет пулом потоков и выполняет graceful reload при обновлении модели.
- **NGINX** балансирует нагрузку, завершает SSL, кэширует статику и защищает от медленных клиентов.

В данном проекте используется **gunicorn** (более простая альтернатива uWSGI) с nginx через docker-compose.

---

## Docker Hub

Образ доступен по адресу:

```bash
docker pull azamatgudiev/credit-default-service:latest
```

Docker Hub: https://hub.docker.com/r/azamatgudiev/credit-default-service
