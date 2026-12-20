"""Сервис загружает версию модели из подключённого каталога."""
import json
import os
from pathlib import Path
from typing import Annotated

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from model import build_model, predict

model_dir = Path(os.getenv('MODEL_PATH', '/models/v1'))
checkpoint = torch.load(model_dir / 'model.pt', map_location='cpu', weights_only=True)
model = build_model(checkpoint['hidden'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()
metadata = json.loads((model_dir / 'metadata.json').read_text(encoding='utf-8'))
app = FastAPI()

Pixel = Annotated[float, Field(ge=0, le=16, allow_inf_nan=False)]
Row = Annotated[list[Pixel], Field(min_length=8, max_length=8)]


class Image(BaseModel):
    image: Annotated[list[Row], Field(min_length=8, max_length=8)]


@app.get('/health')
def health():
    return {'status': 'ok', 'model': metadata}


@app.post('/predict')
def classify(request: Image):
    return {'prediction': predict(model, request.image)[0], 'model_version': metadata['version']}
