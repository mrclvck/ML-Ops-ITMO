"""Назначение алиаса, проверка стадий и загрузка версий."""
import argparse
import os
import mlflow
import mlflow.pytorch
import torch
from mlflow import MlflowClient
from model import make_loaders

parser = argparse.ArgumentParser()
sub = parser.add_subparsers(dest='command', required=True)
a = sub.add_parser('alias')
a.add_argument('version')
s = sub.add_parser('stage')
s.add_argument('version')
s.add_argument('stage', choices=['Staging', 'Production', 'Archived', 'None'])
l = sub.add_parser('load')
l.add_argument('uri')
args = parser.parse_args()
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
client = MlflowClient()
if args.command == 'alias':
    client.set_registered_model_alias('digits-model', 'champion', args.version)
    selected = client.get_model_version_by_alias('digits-model', 'champion')
    print('champion:', selected.version, 'run_id:', selected.run_id)
elif args.command == 'stage':
    client.transition_model_version_stage('digits-model', args.version, args.stage)
    print('Версия', args.version, 'стадия', args.stage)
else:
    net = mlflow.pytorch.load_model(args.uri, map_location='cpu')
    net.eval()
    _, loader = make_loaders(batch_size=16, seed=42)
    x, y = next(iter(loader))
    with torch.inference_mode():
        predicted = net(x).argmax(1)
    print('URI:', args.uri)
    print('Метки:', y.tolist())
    print('Предсказания:', predicted.tolist())
