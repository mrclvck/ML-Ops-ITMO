"""Обучение модели из scripts/model.py и сохранение версии на диск."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import torch
from model import train

version = os.getenv('MODEL_VERSION', 'v1')
if not version or version in ('.', '..') or '/' in version or '\\' in version:
    raise ValueError('MODEL_VERSION должен быть простым именем папки')
model_dir = Path(os.getenv('MODEL_DIR', '/models')) / version
params = {'epochs': 10, 'lr': 0.01, 'hidden': 32, 'seed': 42, 'batch_size': 64}
net, metrics = train(**params)
model_dir.mkdir(parents=True, exist_ok=True)
torch.save({'hidden': params['hidden'], 'state_dict': net.state_dict()}, model_dir / 'model.pt')
metadata = {'version': version, 'accuracy': metrics['accuracy'], 'params': params,
            'trained_at': datetime.now(timezone.utc).isoformat()}
(model_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(f'Сохранено в {model_dir}, accuracy={metrics["accuracy"]:.4f}')
