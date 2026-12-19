import json
from pathlib import Path
import numpy as np
import torch
from model import build_model

checkpoint = torch.load('models/digits/model.pt', map_location='cpu', weights_only=True)
net = build_model(checkpoint['hidden'])
net.load_state_dict(checkpoint['state_dict'])
net.eval()
data = np.load('data/digits/test.npz')
with torch.inference_mode():
    x = torch.from_numpy(data['x'])
    y = torch.from_numpy(data['y'])
    accuracy = (net(x).argmax(1) == y).float().mean().item()
Path('metrics').mkdir(exist_ok=True)
Path('metrics/digits.json').write_text(json.dumps({'accuracy': accuracy}, indent=2) + '\n')
print(f'accuracy={accuracy:.4f}')
