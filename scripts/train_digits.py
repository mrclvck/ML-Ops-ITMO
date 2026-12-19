import os
import subprocess
from pathlib import Path
import mlflow
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from model import build_model

p = yaml.safe_load(Path('params.yaml').read_text())['train']
torch.manual_seed(p['seed'])
data = np.load('data/digits/train.npz')
dataset = TensorDataset(torch.from_numpy(data['x']), torch.from_numpy(data['y']).long())
loader = DataLoader(dataset, batch_size=p['batch_size'], shuffle=True, generator=torch.Generator().manual_seed(p['seed']))
net = build_model(p['hidden'])
optimizer = torch.optim.Adam(net.parameters(), lr=p['lr'])
criterion = nn.CrossEntropyLoss()
mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://127.0.0.1:5000'))
mlflow.set_experiment('digits-dvc')
with mlflow.start_run():
    mlflow.log_params(p)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True)
    if commit.returncode == 0:
        mlflow.set_tag('git_commit', commit.stdout.strip())
    for epoch in range(p['epochs']):
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(net(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        mlflow.log_metric('train_loss', total / len(dataset), step=epoch)
    Path('models/digits').mkdir(parents=True, exist_ok=True)
    torch.save({'hidden': p['hidden'], 'state_dict': net.state_dict()}, 'models/digits/model.pt')
    mlflow.log_artifact('models/digits/model.pt')
    print('MLflow run:', mlflow.active_run().info.run_id)
