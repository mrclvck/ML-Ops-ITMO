"""Обучение двух вариантов и регистрация их как версий одной модели."""
import os
import mlflow
import mlflow.pytorch
import torch
from model import train, make_loaders

mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
mlflow.set_experiment('digits-registry')
for hidden in (16, 32):
    params = {'hidden': hidden, 'lr': 0.01, 'epochs': 10, 'batch_size': 64, 'seed': 42}
    with mlflow.start_run(run_name=f'hidden={hidden}') as run:
        mlflow.log_params(params)
        net, metrics = train(**params, on_epoch=lambda epoch, loss: mlflow.log_metric('train_loss', loss, step=epoch))
        mlflow.log_metric('test_accuracy', metrics['accuracy'])
        _, loader = make_loaders(batch_size=16, seed=42)
        x, _ = next(iter(loader))
        info = mlflow.pytorch.log_model(net, name='model', registered_model_name='digits-model',
                                       input_example=x.numpy(), serialization_format='pickle')
        print(f"run={run.info.run_id} version={info.registered_model_version} accuracy={metrics['accuracy']:.4f}")
