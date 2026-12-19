"""Отправить примеры из Digits и сверить ответы с моделью PyTorch."""
import json
import os
from urllib.request import Request, urlopen

import torch
from sklearn.datasets import load_digits
from model import build_model, predict

url = os.getenv('DIGITS_API_URL', 'http://127.0.0.1:8000')
checkpoint = torch.load('models/digits/model.pt', map_location='cpu', weights_only=True)
model = build_model(checkpoint['hidden'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()
data = load_digits()
for i in range(5):
    image = data.images[i]
    body = json.dumps({'image': image.tolist()}).encode()
    req = Request(url + '/predict', data=body, headers={'Content-Type': 'application/json'}, method='POST')
    with urlopen(req, timeout=10) as response:
        actual = json.load(response)['prediction']
    expected = predict(model, image)[0]
    assert actual == expected, f'API={actual}, PyTorch={expected}'
    print(f'пример={i} метка={data.target[i]} ответ={actual} совпадает с PyTorch')
