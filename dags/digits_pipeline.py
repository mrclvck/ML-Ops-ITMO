"""Ручной DAG для обучения классификатора изображений Digits."""
from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, task


@dag(
    dag_id='digits_training',
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    default_args={'retries': 2, 'retry_delay': timedelta(seconds=10)},
    tags=['ml', 'digits'],
)
def digits_training():
    @task
    def prepare_data():
        import os
        import sys
        import uuid
        from pathlib import Path
        import numpy as np
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split

        sys.path.insert(0, os.getenv('PROJECT_SCRIPTS_DIR', '/opt/airflow/project/scripts'))
        from model import preprocess

        data = load_digits()
        x = preprocess(data.images).numpy()
        y = data.target.astype('int64')
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42, stratify=y
        )
        run_dir = Path(os.getenv('ARTIFACT_DIR', '/opt/airflow/artifacts')) / uuid.uuid4().hex
        run_dir.mkdir(parents=True, exist_ok=True)
        data_path = run_dir / 'digits.npz'
        np.savez_compressed(data_path, x_train=x_train, x_test=x_test,
                            y_train=y_train, y_test=y_test)
        return {'data_path': str(data_path), 'train_count': len(y_train), 'test_count': len(y_test)}

    @task
    def train_model(data_info):
        import os
        import sys
        from pathlib import Path
        import numpy as np
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        sys.path.insert(0, os.getenv('PROJECT_SCRIPTS_DIR', '/opt/airflow/project/scripts'))
        from model import build_model

        params = {'epochs': 10, 'lr': 0.01, 'hidden': 32, 'batch_size': 64, 'seed': 42}
        torch.manual_seed(params['seed'])
        with np.load(data_info['data_path']) as data:
            x_train = torch.from_numpy(data['x_train'])
            y_train = torch.from_numpy(data['y_train']).long()
            x_test = torch.from_numpy(data['x_test'])
            y_test = torch.from_numpy(data['y_test']).long()
        loader = DataLoader(TensorDataset(x_train, y_train), batch_size=params['batch_size'],
                            shuffle=True, generator=torch.Generator().manual_seed(params['seed']))
        model = build_model(params['hidden'])
        optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(params['epochs']):
            for x, y in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            accuracy = (model(x_test).argmax(1) == y_test).float().mean().item()
        model_path = Path(data_info['data_path']).parent / 'model.pt'
        torch.save({'hidden': params['hidden'], 'state_dict': model.state_dict()}, model_path)
        return {'model_path': str(model_path), 'accuracy': accuracy, 'params': params}

    @task
    def report(result):
        print(f"Точность: {result['accuracy']:.4f}")
        print(f"Модель: {result['model_path']}")
        print(f"Параметры: {result['params']}")

    report(train_model(prepare_data()))


digits_training()
