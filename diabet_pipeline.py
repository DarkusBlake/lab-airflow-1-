import pandas as pd
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import logging
from pathlib import Path

# Импортируем функцию обучения из отдельного модуля
from train_diabetes import train

# Настройка логирования
task_logger = logging.getLogger('airflow.task')

# Константы для нового датасета
DATA_URL = 'https://raw.githubusercontent.com/coding-fundamental/Raw_Dataset/refs/heads/main/diabetes.csv'
RAW_DATA_PATH = '/opt/airflow/data/diabetes_raw.csv'
CLEAN_DATA_PATH = '/opt/airflow/data/diabetes_clean.csv'

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

def download_data(**context):
    """Скачивает CSV и сохраняет в RAW_DATA_PATH."""
    try:
        task_logger.info(f"Скачивание данных из {DATA_URL}")
        df = pd.read_csv(DATA_URL)
        # Создаём папку, если её нет
        Path(RAW_DATA_PATH).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(RAW_DATA_PATH, index=False)
        task_logger.info(f"Данные сохранены. Размер: {df.shape}")
        context['ti'].xcom_push(key='raw_shape', value=df.shape)
    except Exception as e:
        task_logger.error(f"Ошибка при скачивании: {e}")
        raise

def clean_data(**context):
    """
    Очистка данных для датасета Diabetes.
    - Удаление строк с некорректными нулевыми значениями в ключевых медицинских показателях.
    - Здесь нет категориальных признаков, требующих кодирования.
    """
    try:
        df = pd.read_csv(RAW_DATA_PATH)
        task_logger.info(f"Исходный размер датасета: {df.shape}")

        # --- Специфичная очистка для датасета Diabetes ---
        # Список колонок, в которых ноль может быть ошибочным или указывать на отсутствие данных
        cols_to_check = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        
        initial_len = len(df)
        # Заменяем 0 на NaN в этих колонках, чтобы их можно было удобно удалить
        df[cols_to_check] = df[cols_to_check].replace(0, pd.NA)
        # Удаляем строки, где есть пропуски в этих критических колонках
        df = df.dropna(subset=cols_to_check).reset_index(drop=True)
        
        task_logger.info(f"Удалено строк с нулевыми значениями: {initial_len - len(df)}")

        # Дополнительно можно удалить явные выбросы, если они известны (например, нереально высокий Insulin)
        # df = df[df['Insulin'] < 500] # Пример

        task_logger.info(f"Размер после очистки: {df.shape}")
        df.to_csv(CLEAN_DATA_PATH, index=False)
        context['ti'].xcom_push(key='clean_shape', value=df.shape)
        
    except Exception as e:
        task_logger.error(f"Ошибка при очистке: {e}")
        raise

# Определяем DAG
dag = DAG(
    dag_id='train_diabetes',
    default_args=default_args,
    start_date=datetime(2025, 3, 1),
    schedule_interval=timedelta(days=1),  # Ежедневно
    concurrency=1,
    max_active_runs=1,
    catchup=False,
)

download_task = PythonOperator(
    task_id='download_diabetes_data',
    python_callable=download_data,
    dag=dag
)

clean_task = PythonOperator(
    task_id='clean_diabetes_data',
    python_callable=clean_data,
    dag=dag
)

train_task = PythonOperator(
    task_id='train_diabetes_model',
    python_callable=train,
    dag=dag
)

download_task >> clean_task >> train_task