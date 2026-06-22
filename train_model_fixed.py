"""
train_model_fixed.py
─────────────────────────────────────────────────────────────────────────────
기존 train_model_new.py 에서 발견된 버그를 수정한 버전.

[수정 내역]
  BUG01  EarlyStopping 미호출      → 학습 루프 안에서 실제로 호출 + best.pt 저장
  BUG02  num_classes 기본값 5      → 6 으로 수정 (6감정 과제)
  BUG03  아키텍처 768→768 불일치   → 문서/predict.py 와 동일한 768→1024→256→64→6
  BUG04  4클래스 sion_text 로드     → 6클래스 train_embeddings.npy / train_labels.npy 사용
                                      + 8:2 stratified split (seed=42)
  공통   하드코딩 /root 경로        → BASE_DIR 변수로 일원화 (로컬/서버 모두 대응)
         device                     → mps / cuda / cpu 자동 분기

※ 실행 확인 필요: 이 코드는 검토용 수정본이다. 실제 GPU/CPU 환경에서 1회 실행해
   import·shape·저장 경로를 검증한 뒤 사용할 것.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

# ── 경로/하이퍼파라미터 ──────────────────────────────────────────────
BASE_DIR = os.environ.get("EMOTION_DIR", os.path.dirname(os.path.abspath(__file__)))
EMB_PATH = os.path.join(BASE_DIR, "train_embeddings.npy")   # (N, 768) float
LAB_PATH = os.path.join(BASE_DIR, "train_labels.npy")       # (N,)    int  (0~5)
BEST_PATH = os.path.join(BASE_DIR, "emotion_model_best.pt")
LAST_PATH = os.path.join(BASE_DIR, "emotion_model.pt")

EPOCHS = 500
LR = 5e-4
BATCH = 512
NUM_CLASSES = 6          # BUG02 fix
INPUT_DIM = 768
PATIENCE = 15
SEED = 42

device = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"사용 장치: {device}")

# ── 데이터 로드 + 8:2 stratified split (BUG04 fix) ───────────────────
print("데이터 로딩 중...")
X = np.load(EMB_PATH).astype(np.float32)
y = np.load(LAB_PATH).astype(np.int64)
assert y.min() >= 0 and y.max() == NUM_CLASSES - 1, \
    f"라벨 범위 이상: uniq={np.unique(y)} (0~{NUM_CLASSES-1} 기대)"

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
print(f"  - train {X_train.shape} / valid {X_valid.shape} / classes {len(np.unique(y))}")


class DenseDataset(Dataset):
    def __init__(self, X_dense, y):
        self.X = X_dense
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx].astype(np.float32)), torch.tensor(self.y[idx], dtype=torch.long)


train_loader = DataLoader(DenseDataset(X_train, y_train), batch_size=BATCH, shuffle=True)
valid_loader = DataLoader(DenseDataset(X_valid, y_valid), batch_size=BATCH)


# ── 모델: 문서/predict.py 와 동일한 1024 폭 (BUG03 fix) ──────────────
class EnhancedEmotionMLP(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, num_classes=NUM_CLASSES):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(1024, 256),       nn.LayerNorm(256),  nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, 64),                              nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.model(x)


model = EnhancedEmotionMLP().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0.0)


class EarlyStopping:
    def __init__(self, patience=PATIENCE):
        self.patience = patience
        self.counter = 0
        self.best_loss = float("inf")

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), BEST_PATH)   # best 스냅샷 저장
            return False
        self.counter += 1
        return self.counter >= self.patience


early_stopping = EarlyStopping(patience=PATIENCE)

print("학습 시작!")
train_losses, valid_losses, valid_accs = [], [], []
for epoch in range(EPOCHS):
    model.train()
    total = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item()
    avg_train = total / len(train_loader)

    model.eval()
    vloss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in valid_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            vloss += criterion(out, yb).item()
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    avg_val = vloss / len(valid_loader)
    val_acc = correct / n * 100

    train_losses.append(avg_train); valid_losses.append(avg_val); valid_accs.append(val_acc)
    print(f"Epoch {epoch+1:3d} | Train {avg_train:.4f} | Val {avg_val:.4f} | Acc {val_acc:.2f}%")

    scheduler.step()

    # BUG01 fix — EarlyStopping 실제 호출
    if early_stopping(avg_val, model):
        print(f"Early Stopping! (epoch {epoch+1}, best val loss {early_stopping.best_loss:.4f})")
        break

torch.save(model.state_dict(), LAST_PATH)
np.save(os.path.join(BASE_DIR, "train_losses.npy"), np.array(train_losses))
np.save(os.path.join(BASE_DIR, "valid_losses.npy"), np.array(valid_losses))
np.save(os.path.join(BASE_DIR, "valid_accs.npy"), np.array(valid_accs))
print(f"저장 완료 -> {LAST_PATH} / {BEST_PATH}")
