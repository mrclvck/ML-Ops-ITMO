"""Учебный HTTP-сервис для классификатора изображений 8×8."""
import math
import os
from pathlib import Path

import torch
from flask import Flask, jsonify, request
from model import build_model, predict

MODEL_PATH = Path(os.getenv('MODEL_PATH', 'models/digits/model.pt'))
checkpoint = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
model = build_model(checkpoint['hidden'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()
app = Flask(__name__)


@app.get('/health')
def health():
    return jsonify(status='ok')


@app.post('/predict')
def classify():
    payload = request.get_json(silent=True)
    image = payload.get('image') if isinstance(payload, dict) else None
    if not isinstance(image, list) or len(image) != 8:
        return jsonify(error='image must be an 8x8 array with values between 0 and 16'), 400
    for row in image:
        if not isinstance(row, list) or len(row) != 8:
            return jsonify(error='image must be an 8x8 array with values between 0 and 16'), 400
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 16:
                return jsonify(error='image must be an 8x8 array with values between 0 and 16'), 400
    return jsonify(prediction=predict(model, image)[0])


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
