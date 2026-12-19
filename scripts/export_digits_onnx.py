"""Экспорт модели из DVC и сравнение выхода с ONNX Runtime."""
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from model import build_model, make_loaders

checkpoint_path = Path('models/digits/model.pt')
if not checkpoint_path.exists():
    raise SystemExit('Нет models/digits/model.pt. Выполните uv run dvc repro digits_evaluate')
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
model = build_model(checkpoint['hidden'])
model.load_state_dict(checkpoint['state_dict'])
model.eval()
_, loader = make_loaders(batch_size=16, seed=42)
x, labels = next(iter(loader))
path = Path('models/digits/digits.onnx')
path.parent.mkdir(parents=True, exist_ok=True)
torch.onnx.export(model, (x,), str(path), input_names=['pixels'], output_names=['scores'],
                  dynamo=True, external_data=False)
onnx.checker.check_model(onnx.load(str(path)))
session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
with torch.inference_mode():
    expected = model(x).numpy()
actual = session.run(None, {'pixels': x.numpy()})[0]
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
print('Сохранено:', path)
print('Форма входа:', x.shape, '(батч 16, 64 нормализованных признака)')
print('Максимальное отклонение:', np.max(np.abs(actual - expected)))
print('Метки:', labels.tolist())
print('Предсказания:', actual.argmax(1).tolist())
