import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ── 데이터 로딩 (희소 행렬 그대로 유지 → 메모리 절약) ──
X_train = sp.load_npz("X_train.npz")
X_valid = sp.load_npz("X_valid.npz")
y_train = np.load("y_train.npy").astype(np.int64)
y_valid = np.load("y_valid.npy").astype(np.int64)


class SparseDataset(Dataset):
    """배치를 꺼낼 때만 dense 변환 → 전체 .toarray()로 인한 OOM 방지"""
    def __init__(self, X, y):
        self.X = X.tocsr()
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx].toarray()[0].astype(np.float32))
        return x, int(self.y[idx])


train_loader = DataLoader(SparseDataset(X_train, y_train), batch_size=128, shuffle=True)
valid_loader = DataLoader(SparseDataset(X_valid, y_valid), batch_size=256)


# ── 모델 ──
class EmotionMLP(nn.Module):
    def __init__(self, input_dim=10000, num_classes=5):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128),       nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 64),        nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.model(x)


device = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 장치: {device}")

model = EmotionMLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)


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

print("학습 시작!")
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
    print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} "
          f"| Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    scheduler.step(avg_val_loss)
    if early_stopping(avg_val_loss, model):
        print(f"Early Stopping! (epoch {epoch+1})")
        break

torch.save(model.state_dict(), "emotion_model.pt")
np.save("train_losses.npy", np.array(train_losses))
np.save("valid_losses.npy", np.array(valid_losses))
np.save("valid_accs.npy",   np.array(valid_accs))
print("\n학습 완료 및 저장!")
