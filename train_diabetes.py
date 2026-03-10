import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import mlflow
from mlflow.models import infer_signature
import joblib
import logging

# Настройка логгера
log = logging.getLogger('airflow.task')

def train():
    """Обучает модель логистической регрессии для предсказания диабета."""
    try:
        # 1. Загрузка данных
        df = pd.read_csv('/opt/airflow/data/diabetes_clean.csv')
        log.info(f"Данные для обучения загружены. Размер: {df.shape}")

        # 2. Разделение на признаки и целевую переменную
        target_col = 'Outcome'
        feature_cols = [col for col in df.columns if col != target_col]
        
        X = df[feature_cols]
        y = df[target_col]

        # 3. Разделение на train/test
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        log.info(f"Размер обучающей выборки: {X_train.shape}, валидационной: {X_val.shape}")

        # 4. Масштабирование признаков (важно для логистической регрессии)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # 5. Настройка эксперимента MLflow
        mlflow.set_experiment("diabetes_classification")
        
        with mlflow.start_run():
            # 6. Определение модели и сетки параметров
            lr = LogisticRegression(random_state=42, max_iter=1000, solver='liblinear')
            
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],  # обратная сила регуляризации
                'penalty': ['l1', 'l2'],
                'class_weight': [None, 'balanced']
            }

            # 7. Поиск по сетке с кросс-валидацией
            clf = GridSearchCV(lr, param_grid, cv=5, scoring='roc_auc', n_jobs=-1)
            clf.fit(X_train_scaled, y_train)
            
            best_model = clf.best_estimator_
            log.info(f"Лучшие параметры: {clf.best_params_}")

            # 8. Предсказания и оценка
            y_pred = best_model.predict(X_val_scaled)
            y_pred_proba = best_model.predict_proba(X_val_scaled)[:, 1]
            
            accuracy = accuracy_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred)
            roc_auc = roc_auc_score(y_val, y_pred_proba)
            
            log.info(f"Accuracy: {accuracy:.4f}, F1: {f1:.4f}, ROC-AUC: {roc_auc:.4f}")

            # 9. Логирование в MLflow
            mlflow.log_params(clf.best_params_)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_score", f1)
            mlflow.log_metric("roc_auc", roc_auc)
            
            # Логирование scaler и модели
            mlflow.sklearn.log_model(scaler, "scaler")
            
            signature = infer_signature(X_train_scaled, y_pred)
            mlflow.sklearn.log_model(best_model, "model", signature=signature)
            
            # 10. Сохранение модели локально (опционально)
            model_path = '/opt/airflow/models/diabetes_model.pkl'
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            with open(model_path, "wb") as file:
                joblib.dump({
                    'model': best_model,
                    'scaler': scaler,
                    'features': feature_cols
                }, file)
            log.info(f"Модель сохранена в {model_path}")
            
    except Exception as e:
        log.error(f"Ошибка при обучении: {e}")
        raise
