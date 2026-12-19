from pathlib import Path
import numpy as np
import yaml
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

params = yaml.safe_load(Path('params.yaml').read_text())['prepare']
data = load_digits()
x_train, x_test, y_train, y_test = train_test_split(
    data.images.astype('float32') / 16, data.target, stratify=data.target,
    test_size=params['test_size'], random_state=params['seed'])
Path('data/digits').mkdir(parents=True, exist_ok=True)
np.savez_compressed('data/digits/train.npz', x=x_train.reshape(-1, 64), y=y_train)
np.savez_compressed('data/digits/test.npz', x=x_test.reshape(-1, 64), y=y_test)
print(f'train={len(y_train)}, test={len(y_test)}')
