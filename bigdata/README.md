# Big Data Analyzer

Flask-приложение для загрузки больших датасетов, анализа, обучения ML-модели и визуализации результатов.

## Что умеет

- загружать файлы до 500 MB (CSV, JSON, XLSX)
- показывать сводную информацию о датасете
- строить графики: гистограммы, корреляционную матрицу, scatter plot, bar chart пропущенных значений
- обучать модель (Linear Regression, Logistic Regression, Random Forest)
- показывать метрики и графики результатов (confusion matrix, actual vs predicted, feature importance)

## Быстрый старт (через Docker)

Нужен только Docker Desktop.

```bash
git clone https://github.com/ВАШ_ЛОГИН/bigdata-analyzer.git
cd bigdata-analyzer
docker-compose up --build
```

Открой браузер: http://localhost:5000

## Запуск без Docker

Нужен Python 3.10+.

```bash
pip install -r requirements.txt
python app.py
```

Открой браузер: http://localhost:5000

## Тестовый датасет

Если нет своего датасета - сгенерируй тестовый (100 000 строк):

```bash
python generate_dataset.py
```

Создаст файл `sample_data.csv`. Загрузи его в приложение.

## Как пользоваться

**Шаг 1 - Upload**

- Нажми на зону загрузки или перетащи файл
- Поддерживаются CSV, JSON, XLSX
- Нажми Upload & Load

**Шаг 2 - Analyze**

- Посмотри сводку: количество строк, столбцов, пропусков
- Нажми Analyze & Visualize - система построит графики

**Шаг 3 - Train Model**

- Выбери целевой столбец (что предсказываем)
- Выбери тип модели или оставь Auto
- Выбери признаки или оставь пустым (возьмёт все числовые)
- Нажми Train Model

**Шаг 4 - Results**

- Посмотри метрики: Accuracy (классификация) или R²/RMSE (регрессия)
- Посмотри графики: confusion matrix, actual vs predicted, feature importance

## Модели

| Задача | Модели |
|--------|--------|
| Классификация (целевой столбец категориальный или <= 10 уникальных значений) | Logistic Regression, Random Forest Classifier |
| Регрессия (числовой столбец с большим разнообразием значений) | Linear Regression, Random Forest Regressor |

Auto-режим определяет задачу автоматически.

## Структура проекта

```
bigdata-analyzer/
- app.py                 # Flask-приложение, все маршруты и ML-логика
- requirements.txt       # зависимости Python
- Dockerfile
- docker-compose.yml
- generate_dataset.py    # генератор тестового датасета
- templates/
  - index.html           # весь фронтенд
- uploads/               # загруженные файлы
- static/plots/          # сгенерированные графики
```

## API

| Метод | URL | Описание |
|-------|-----|----------|
| GET | / | Веб-интерфейс |
| POST | /upload | Загрузка файла, возвращает info о датасете |
| POST | /analyze | Анализ и построение графиков |
| POST | /train | Обучение модели и результаты |

## Возможные проблемы

**Порт 5000 занят**

Измени порт в docker-compose.yml: `"5001:5000"`, открывай http://localhost:5001

**Файл не загружается**

Проверь кодировку CSV - поддерживаются UTF-8, latin-1, cp1251.

**Ошибка при обучении**

Убедись что выбранный целевой столбец не содержит только пропуски.
Попробуй выбрать другой target или другие признаки.
