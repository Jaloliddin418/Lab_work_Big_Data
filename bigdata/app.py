import os
import uuid
import pandas as pd
import numpy as np
from flask import Flask, request, render_template, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

os.makedirs('uploads', exist_ok=True)
os.makedirs('static/plots', exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'

datasets = {}


def загрузить_файл(filepath):
    ext = filepath.rsplit('.', 1)[-1].lower()
    if ext == 'csv':
        for enc in ['utf-8', 'latin-1', 'cp1251']:
            try:
                return pd.read_csv(filepath, encoding=enc, low_memory=False)
            except Exception:
                continue
    elif ext == 'json':
        return pd.read_json(filepath)
    elif ext in ['xlsx', 'xls']:
        return pd.read_excel(filepath)
    raise ValueError(f'Формат не поддерживается: {ext}')


def типы_столбцов(df):
    числовые = df.select_dtypes(include=[np.number]).columns.tolist()
    категориальные = df.select_dtypes(include=['object', 'category']).columns.tolist()
    return числовые, категориальные


def путь_графика(name):
    fname = f"{name}_{uuid.uuid4().hex[:8]}.png"
    return f"static/plots/{fname}", f"plots/{fname}"


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'Файл не найден'}), 400
    f = request.files['file']
    if not f.filename:
        return jsonify({'error': 'Имя файла пустое'}), 400

    filename = secure_filename(f.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    f.save(filepath)

    try:
        df = загрузить_файл(filepath)
    except Exception as e:
        return jsonify({'error': str(e)}), 400

    dataset_id = uuid.uuid4().hex
    datasets[dataset_id] = {'df': df, 'filepath': filepath, 'filename': filename}

    числовые, категориальные = типы_столбцов(df)

    info = {
        'dataset_id': dataset_id,
        'filename': filename,
        'rows': len(df),
        'columns': len(df.columns),
        'size_mb': round(os.path.getsize(filepath) / 1024 / 1024, 2),
        'column_names': df.columns.tolist(),
        'numeric_columns': числовые,
        'categorical_columns': категориальные,
        'missing_values': int(df.isnull().sum().sum()),
        'dtypes': {col: str(df[col].dtype) for col in df.columns},
        'preview': df.head(5).fillna('').to_dict(orient='records'),
        'stats': df.describe().fillna('').to_dict(),
    }
    return jsonify(info)


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    dataset_id = data.get('dataset_id')
    if dataset_id not in datasets:
        return jsonify({'error': 'Датасет не найден'}), 404

    df = datasets[dataset_id]['df'].copy()
    числовые, категориальные = типы_столбцов(df)
    plots = []

    if len(числовые) >= 1:
        cols = числовые[:4]
        fig, axes = plt.subplots(len(cols), 1, figsize=(10, 3 * len(cols)))
        if len(cols) == 1:
            axes = [axes]
        for i, col in enumerate(cols):
            axes[i].hist(df[col].dropna(), bins=40, color='#6C63FF', edgecolor='white', alpha=0.85)
            axes[i].set_title(f'Распределение: {col}', fontsize=11)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Количество')
        plt.tight_layout()
        path, url = путь_графика('hist')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': 'Распределение числовых столбцов', 'url': url})

    if len(числовые) >= 2:
        cols = числовые[:10]
        corr = df[cols].corr()
        plt.figure(figsize=(max(6, len(cols)), max(5, len(cols) - 1)))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                    linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
        plt.title('Матрица корреляций', fontsize=13)
        plt.tight_layout()
        path, url = путь_графика('corr')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': 'Матрица корреляций', 'url': url})

    if len(категориальные) > 0:
        col = категориальные[0]
        vc = df[col].value_counts().head(15)
        plt.figure(figsize=(10, 4))
        vc.plot(kind='bar', color='#FF6584', edgecolor='white')
        plt.title(f'Топ значений: {col}', fontsize=11)
        plt.xlabel(col)
        plt.ylabel('Количество')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        path, url = путь_графика('bar')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': f'Топ категорий: {col}', 'url': url})

    if len(числовые) >= 2:
        x_col, y_col = числовые[0], числовые[1]
        sample = df[[x_col, y_col]].dropna().sample(min(2000, len(df)))
        plt.figure(figsize=(8, 5))
        plt.scatter(sample[x_col], sample[y_col],
                    alpha=0.4, color='#43C6AC', s=15, edgecolors='none')
        plt.title(f'Диаграмма рассеяния: {x_col} и {y_col}', fontsize=11)
        plt.xlabel(x_col)
        plt.ylabel(y_col)
        plt.tight_layout()
        path, url = путь_графика('scatter')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': f'Диаграмма рассеяния: {x_col} и {y_col}', 'url': url})

    пропуски = df.isnull().sum()
    пропуски = пропуски[пропуски > 0].sort_values(ascending=False).head(15)
    if len(пропуски) > 0:
        plt.figure(figsize=(10, 4))
        пропуски.plot(kind='bar', color='#F7971E', edgecolor='white')
        plt.title('Пропущенные значения по столбцам', fontsize=11)
        plt.ylabel('Количество')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        path, url = путь_графика('missing')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': 'Пропущенные значения', 'url': url})

    stats = {
        'shape': list(df.shape),
        'numeric_cols': len(числовые),
        'categorical_cols': len(категориальные),
        'missing_total': int(df.isnull().sum().sum()),
        'duplicates': int(df.duplicated().sum()),
        'memory_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
    }
    return jsonify({'plots': plots, 'stats': stats})


@app.route('/train', methods=['POST'])
def train():
    data = request.json
    dataset_id = data.get('dataset_id')
    target = data.get('target')
    features = data.get('features', [])
    model_type = data.get('model_type', 'auto')

    if dataset_id not in datasets:
        return jsonify({'error': 'Датасет не найден'}), 404
    if not target:
        return jsonify({'error': 'Не выбран целевой столбец'}), 400

    df = datasets[dataset_id]['df'].copy()

    if not features:
        числовые, _ = типы_столбцов(df)
        features = [c for c in числовые if c != target]

    if not features:
        return jsonify({'error': 'Нет столбцов-признаков'}), 400

    subset = df[features + [target]].dropna()
    if len(subset) < 20:
        return jsonify({'error': 'Слишком мало данных после удаления пустых строк'}), 400

    le = LabelEncoder()
    for col in features:
        if subset[col].dtype == object:
            subset = subset.copy()
            subset[col] = le.fit_transform(subset[col].astype(str))

    задача_классификация = (
        subset[target].dtype == object or
        subset[target].nunique() <= 10
    )

    if subset[target].dtype == object:
        subset = subset.copy()
        subset[target] = le.fit_transform(subset[target].astype(str))

    X = subset[features].values
    y = subset[target].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    if задача_классификация:
        if model_type == 'logistic' or model_type == 'auto':
            model = LogisticRegression(max_iter=500)
            model_name = 'Логистическая регрессия'
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model_name = 'Случайный лес (классификация)'
    else:
        if model_type == 'linear' or model_type == 'auto':
            model = LinearRegression()
            model_name = 'Линейная регрессия'
        else:
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model_name = 'Случайный лес (регрессия)'

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    plots = []
    metrics = {
        'model': model_name,
        'train_size': len(X_train),
        'test_size': len(X_test)
    }

    if задача_классификация:
        metrics['accuracy'] = round(float(accuracy_score(y_test, y_pred)), 4)
        metrics['type'] = 'classification'

        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(7, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    linewidths=0.5, cbar_kws={'shrink': 0.8})
        plt.title(f'Матрица ошибок — {model_name}', fontsize=11)
        plt.ylabel('Реальные значения')
        plt.xlabel('Предсказанные значения')
        plt.tight_layout()
        path, url = путь_графика('cm')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': 'Матрица ошибок', 'url': url})

        if hasattr(model, 'feature_importances_'):
            imp = pd.Series(
                model.feature_importances_, index=features
            ).sort_values(ascending=False).head(15)
            plt.figure(figsize=(9, 4))
            imp.plot(kind='bar', color='#6C63FF', edgecolor='white')
            plt.title('Важность признаков', fontsize=11)
            plt.ylabel('Важность')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            path, url = путь_графика('importance')
            plt.savefig(path, dpi=100, bbox_inches='tight')
            plt.close()
            plots.append({'title': 'Важность признаков', 'url': url})
            metrics['top_features'] = imp.head(5).to_dict()

    else:
        metrics['r2'] = round(float(r2_score(y_test, y_pred)), 4)
        metrics['rmse'] = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
        metrics['type'] = 'regression'

        plt.figure(figsize=(7, 5))
        plt.scatter(y_test, y_pred, alpha=0.5, color='#43C6AC', s=20, edgecolors='none')
        mn = min(y_test.min(), y_pred.min())
        mx = max(y_test.max(), y_pred.max())
        plt.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Идеальное предсказание')
        plt.title(f'Реальные vs Предсказанные — {model_name}', fontsize=11)
        plt.xlabel('Реальные значения')
        plt.ylabel('Предсказанные значения')
        plt.legend()
        plt.tight_layout()
        path, url = путь_графика('pred')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': 'Реальные vs Предсказанные', 'url': url})

        остатки = y_test - y_pred
        plt.figure(figsize=(8, 4))
        plt.hist(остатки, bins=40, color='#FF6584', edgecolor='white', alpha=0.85)
        plt.axvline(0, color='black', linestyle='--', linewidth=1)
        plt.title('Распределение остатков', fontsize=11)
        plt.xlabel('Остаток')
        plt.ylabel('Количество')
        plt.tight_layout()
        path, url = путь_графика('residuals')
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        plots.append({'title': 'Распределение остатков', 'url': url})

        if hasattr(model, 'feature_importances_'):
            imp = pd.Series(
                model.feature_importances_, index=features
            ).sort_values(ascending=False).head(15)
            plt.figure(figsize=(9, 4))
            imp.plot(kind='bar', color='#6C63FF', edgecolor='white')
            plt.title('Важность признаков', fontsize=11)
            plt.ylabel('Важность')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            path, url = путь_графика('importance')
            plt.savefig(path, dpi=100, bbox_inches='tight')
            plt.close()
            plots.append({'title': 'Важность признаков', 'url': url})

    return jsonify({'metrics': metrics, 'plots': plots})


@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory('static', filename)


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
