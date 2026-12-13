# Детектор сгенерированного текста

Символьный TF-IDF (n-граммы 2-4) и логистическая регрессия, обученные на `public.parquet`.
Модель лежит в репозитории: `model/tfidf_lr.pkl`, скачивать ничего не нужно.

## Окружение

- Python 3.11, CUDA не нужен, достаточно CPU и 2 GB RAM
- Зависимости: `pip install -r requirements.txt`
- Файл модели весит 6 MB, на 4 000 документов уходит около 5 секунд

## Разметка

```
python predict.py --input input.jsonl --output predictions.csv
```

На входе JSONL с полями `id` и `text`, на выходе CSV `id,score,pred`.
Скор - решение логистической регрессии, `pred = 1`, если скор не меньше порога 0.846.
От текста берутся первые 10 000 символов. Повторный запуск даёт тот же файл.

## Самопроверка

```
python predict.py --input sample_input.jsonl --output sample_predictions.csv
python to_jsonl.py --input public.parquet --output public.jsonl
python predict.py --input public.jsonl --output predictions.csv
python evaluate.py --labels public.parquet --predictions predictions.csv
```

Метрики на всей публичной выборке будут завышены: на ней же модель и училась.
Честные цифры на отложенных данных даёт `python exp/eval_final.py`. Для него нужны
`torch`, `transformers` и скачанная с Hugging Face модель эмбеддингов, для разметки они не нужны.

## Обучение

```
python train.py train
```

## Структура

- `train.py` и `predict.py` - обучение и разметка
- `evaluate.py`, `baseline_tfidf.py` - скрипты организаторов
- `exp/` - эксперименты: сравнение методов, проверка на незнакомых генераторах, дообучение XLM-R (`exp/ft.py`)
- `results/methods.json` - метрики всех методов, `results/errors.json` - метрики по длине и языку, примеры ошибок
- `report.md` - отчёт
