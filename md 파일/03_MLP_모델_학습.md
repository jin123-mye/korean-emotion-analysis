# 3단계 — PyTorch MLP 모델 학습

> 담당: Engineer (양은총)

---

## 환경 설정

```bash
pip3 install torch numpy scipy
python3 train_model.py
```

---

## 모델 구조

| 레이어 | 크기 | 활성화 |
|--------|------|--------|
| Input | 10,000 | - |
| Hidden 1 | 256 | ReLU + Dropout(0.3) |
| Hidden 2 | 128 | ReLU + Dropout(0.3) |
| Hidden 3 | 64 | ReLU |
| Output | 5 | Softmax |

## 학습 설정

| 파라미터 | 값 |
|----------|-----|
| 손실 함수 | CrossEntropyLoss |
| 옵티마이저 | Adam (lr=0.001) |
| 배치 크기 | 64 |
| 최대 에포크 | 100 |
| Early Stopping | patience=10 |
| 학습률 스케줄 | ReduceLROnPlateau (factor=0.5) |

---

## 학습 코드 (`train_model.py`)

```python
import torch
import torch.nn as nn
import numpy as np
import scipy.sparse as sp
from torch.utils.data import DataLoader, TensorDataset

# 데이터 로딩
X_train = sp.load_npz("X_train.npz").toarray().astype(np.float32)
X_valid = sp.load_npz("X_valid.npz").toarray().astype(np.float32)
y_train = np.load("y_train.npy").astype(np.int64)
y_valid = np.load("y_valid.npy").astype(np.int64)

train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=64, shuffle=True)
valid_loader = DataLoader(TensorDataset(torch.tensor(X_valid), torch.tensor(y_valid)), batch_size=64)

# 모델 정의
class EmotionMLP(nn.Module):
    def __init__(self, input_dim=10000, num_classes=5):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),       nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.model(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmotionMLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

# Early Stopping
class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = patience
        self.counter = 0
        self.best_loss = float('inf')
    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), "emotion_model_best.pt")
            return False
        self.counter += 1
        return self.counter >= self.patience

early_stopping = EarlyStopping(patience=10)
train_losses, valid_losses, valid_accs = [], [], []

# 학습 루프
for epoch in range(100):
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_train_loss = total_loss / len(train_loader)

    model.eval()
    val_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in valid_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            out = model(X_batch)
            val_loss += criterion(out, y_batch).item()
            correct += (out.argmax(1) == y_batch).sum().item()
            total += len(y_batch)
    avg_val_loss = val_loss / len(valid_loader)
    val_acc = correct / total * 100

    train_losses.append(avg_train_loss)
    valid_losses.append(avg_val_loss)
    valid_accs.append(val_acc)
    print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    scheduler.step(avg_val_loss)
    if early_stopping(avg_val_loss, model):
        print(f"Early Stopping! (epoch {epoch+1})")
        break

# 저장
torch.save(model.state_dict(), "emotion_model.pt")
np.save("train_losses.npy", np.array(train_losses))
np.save("valid_losses.npy", np.array(valid_losses))
np.save("valid_accs.npy",   np.array(valid_accs))
print("저장 완료!")
```

---

## 산출 파일

- `emotion_model.pt` — 최종 모델
- `emotion_model_best.pt` — 최적 모델 (Early Stopping 기준)
- `train_losses.npy`, `valid_losses.npy`, `valid_accs.npy`

---

## 주의사항

- Mac Apple Silicon(M1/M2/M3): `device = torch.device('mps')` 로 변경 시 GPU 가속 가능
- 메모리 부족 시 `batch_size=32` 로 줄이기
- Early Stopping 너무 빨리 발동 시 `patience=15` 로 늘리기
