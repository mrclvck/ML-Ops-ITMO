"""Классификация рукописных цифр на изображениях 8 × 8."""

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def preprocess(images):
    """Преобразует одно изображение или пакет в матрицу размера N × 64."""
    x = torch.as_tensor(images, dtype=torch.float32)
    if x.ndim not in (2, 3) or x.shape[-2:] != (8, 8):
        raise ValueError("Ожидается изображение 8 × 8 или пакет N × 8 × 8")
    return x.reshape(-1, 64) / 16.0


def build_model(hidden=32):
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def make_loaders(batch_size=64, seed=42):
    """Перемешиваем только обучающие данные. Последний батч сохраняем."""
    data = load_digits()
    labels = data.target
    x = preprocess(data.images)
    y = torch.tensor(labels, dtype=torch.long)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=labels
    )

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False
    )
    return train_loader, test_loader


def train(epochs=60, lr=0.01, hidden=32, seed=42, batch_size=64, on_epoch=None):
    torch.manual_seed(seed)
    train_loader, test_loader = make_loaders(batch_size, seed)
    model = build_model(hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        if on_epoch is not None:
            on_epoch(epoch, total_loss / len(train_loader.dataset))

    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in test_loader:
            predictions = model(x).argmax(dim=1)
            correct += (predictions == y).sum().item()
    accuracy = correct / len(test_loader.dataset)
    return model, {"accuracy": accuracy}


@torch.inference_mode()
def predict(model, images):
    return model(preprocess(images)).argmax(dim=1).tolist()


if __name__ == "__main__":
    net, metrics = train()
    print(f"Точность на тестовой выборке: {metrics['accuracy']:.2%}")
    torch.save(net.state_dict(), "digits.pt")
