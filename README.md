# Прогноз спроса и розничных продаж (Rossmann Store Sales)

Курсовой проект по дисциплине «Инженерия систем искусственного интеллекта», тема 12.

- **Автор:** Сафина Азалия Радиковна, группа ПМ-2-23, Казань
- **Руководитель:** доц. Абдуллин А. И., кафедра ЦСМ
- **Версия:** 3.0 (нейросетевой ансамбль), 2026
- **Репозиторий:** https://github.com/misbakhova222-netizen/kursovaya

## 1. Задача и результаты

Прогноз дневной выручки (`Sales`) каждого из 1115 магазинов Rossmann **на 7 дней вперёд**. Стратегия прямая (direct): признаки берутся только из истории не позднее D−7, целевая переменная `log1p(Sales)`, прогноз `expm1`. Признак `Customers` не используется, так как в момент прогноза он неизвестен (утечка данных).

Хронологический сплит (только `Open==1` и `Sales>0`):

| Выборка | Период | Строк |
|---|---|---|
| train | 2013-01-14 … 2014-12-31 | 634 775 |
| val | 2015-01-01 … 2015-05-31 | 135 237 |
| test | 2015-06-01 … 2015-07-31 | 58 611 |

Результаты на тесте:

| Модель | WAPE | RMSE |
|---|---|---|
| Сезонный наивный, лаг 7 | 30,76 % | 2797 |
| Сезонный наивный, лаг 14 | 11,90 % | 1214 |
| LightGBM (бейзлайн) | 7,81 % | 808 |
| MLP с эмбеддингами (exp1) | 8,46 % | 887 |
| N-BEATSx (a / b / c) | 7,81 / 7,79 / 7,74 % | – |
| **Ансамбль (MLP + 3×N-BEATSx)** | **7,58 %** | **795** |

Ансамбль примерно на 3 % по WAPE лучше LightGBM (разница −0,23 п.п., 95 % ДИ [−0,29; −0,17]) и в 4,1 раза лучше наивного прогноза с лагом 7. Разброс между запусками (seed, железо) составляет 0,3–0,5 п.п., поэтому вывод осторожный: паритет с небольшим преимуществом. ONNX-модели совпадают с PyTorch с точностью около 1e-7; прогноз сервиса занимает около 17 мс на CPU (Apple M4).

## 2. Данные и лицензия

Kaggle «Rossmann Store Sales»: https://www.kaggle.com/competitions/rossmann-store-sales

Нужны файлы `train.csv` и `store.csv`. Положите их в папку `data/`. В репозиторий данные не добавляются. Условия использования указаны в правилах соревнования (раздел Rules / Data) — использовать данные можно в рамках этих правил; дата скачивания: `<дата>`.

Для проверки без Kaggle-данных: `python src/make_synthetic.py data_synth` (синтетика, цифры будут не настоящие).

## 3. Установка

Требуется Python 3.11–3.12 (для 3.13+ могут отсутствовать сборки torch/onnxruntime).

```bash
# macOS: LightGBM требует OpenMP
brew install libomp

python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Как воспроизвести обучение

Команды выполняются из корня проекта по порядку. Параметры экспериментов лежат в `configs/train.yaml`, seed фиксирован (42).

```bash
python src/eda.py                  # графики EDA и статистика         -> reports/eda_*
python src/train_lgb.py            # наивные бейзлайны + LightGBM     -> reports/baseline_metrics.json, models/lgb.txt
python src/train_nn.py             # 4 эксперимента MLP               -> reports/experiments.csv, models/best.pt
python src/export_onnx.py          # MLP в ONNX (opset 17)            -> models/model.onnx, reports/onnx_report.json
python src/train_nbeats.py         # 3 запуска N-BEATSx + ансамбль    -> models/nbeats_*.pt, reports/ensemble_nn.json
python src/export_ensemble.py      # N-BEATSx в ONNX                  -> models/nbeats_*.onnx
python src/check_serving.py        # сервис против PyTorch (train/serve skew) -> reports/serving_check.json
python src/analysis.py             # SHAP, пермутации, разбор ошибок  -> reports/an_*
python src/bootstrap_ci.py         # доверительные интервалы
python src/economics.py            # CAPEX/OPEX/TCO (настройки в configs/economics.yaml)
python -m pytest -q                # 9 автотестов
```

Результаты могут отличаться на 0,3–0,5 п.п. в зависимости от железа и версий библиотек.

## 5. Как запустить web-приложение

Нужны артефакты после обучения: `models/*.onnx`, `artifacts/*.json` и `data/history_tail.csv`.

**Локально**

```bash
# окно 1: API (из корня проекта)
PYTHONPATH=src uvicorn src.api:app --port 8000

# окно 2: интерфейс
streamlit run web/app.py           # http://localhost:8501
```

Документация API (Swagger): http://localhost:8000/docs

**Docker**

```bash
docker compose up --build          # API: :8000, интерфейс: :8501
```

В контейнере установлен только инференс (onnxruntime), PyTorch и LightGBM не нужны.

## 6. Пример запроса (curl)

```bash
curl localhost:8000/health

curl -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"store": 1, "date": "2015-07-20", "promo": 1}'
```

Ответ:

```json
{
  "store": 1,
  "date": "2015-07-20",
  "forecast": 4849.0,
  "inference_ms": 5.4,
  "model": "ensemble-4 (MLP + 3×N-BEATS)",
  "closed": false,
  "members": {"mlp": 5336.3, "nbeats_a": 4648.3, "nbeats_b": 4670.4, "nbeats_c": 4741.1},
  "actual": 4395.0
}
```

Поля запроса: `store` (1–1115), `date` (YYYY-MM-DD), необязательные `promo` (0/1), `state_holiday` (`0`, `a`, `b`, `c`), `school_holiday` (0/1). Некорректный запрос возвращает код 422. Поле `actual` заполняется, только если для этой даты есть факт в истории.

## 7. Известные ограничения

- Тестовый период — два летних месяца 2015 года; Рождество и Пасха в тест не попали.
- Горизонт фиксирован (7 дней, прямая стратегия), другие горизонты требуют переобучения.
- Преимущество ансамбля над LightGBM небольшое (около 3 %) и сравнимо с шумом запусков.
- Нет интервального прогноза (только точечный), нет внешних признаков (погода, события).
- Для нового магазина без истории прогноз недоступен (cold start).
- Фаза акций сдвигается: в 12 из 15 худших ошибок акция идёт сегодня, но не шла 7 дней назад.
- Модель обучена на данных 2013–2015 годов, на новых данных нужны мониторинг и переобучение (дрейф).
- Цены в расчёте экономики примерные (из методички), проект при них не окупается.
- Сборка Docker-образа в среде автора отдельно не проверялась: `<подтвердить после docker compose up --build>`.

## 8. Структура проекта

```
src/        код: данные и признаки, модели, обучение, ONNX, API (inference.py, api.py)
web/        интерфейс Streamlit
configs/    train.yaml, economics.yaml
tests/      pytest-тесты (API, отсутствие утечки, ансамбль, ONNX)
models/     веса и ONNX-модели
artifacts/  параметры предобработки
reports/    метрики, графики, анализ
data/       train.csv, store.csv (не в репозитории)
```

## 9. Использование генеративного ИИ

`<заполнить по требованию методички: какие инструменты использовались (например, Claude), для чего, и что проверено и переписано самостоятельно>`

## 10. Контакты и версия

Сафина А. Р., ПМ-2-23, версия 3.0. Репозиторий: `<ссылка>`. Лицензия кода: `<например, MIT>`.
