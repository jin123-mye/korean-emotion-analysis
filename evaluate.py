import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# 한글 폰트 (Mac)
plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False


class EmotionMLP(nn.Module):
    def __init__(self, input_dim=10000, num_classes=5):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128),       nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 64),        nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 5),
        )

    def forward(self, x):
        return self.model(x)


device = torch.device("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")

model = EmotionMLP().to(device)
model.load_state_dict(torch.load("emotion_model_best.pt", map_location=device))
model.eval()

X_test = sp.load_npz("X_test.npz").tocsr()
y_test = np.load("y_test.npy")

# 배치 단위 예측 (메모리 절약)
preds = []
with torch.no_grad():
    for i in range(0, X_test.shape[0], 512):
        batch = X_test[i:i+512].toarray().astype(np.float32)
        out = model(torch.from_numpy(batch).to(device))
        preds.append(out.argmax(1).cpu().numpy())
preds = np.concatenate(preds)

LABELS = ['기쁨', '슬픔', '분노', '불안', '놀람']
print(classification_report(y_test, preds, target_names=LABELS, digits=3))

# Confusion Matrix
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=LABELS, yticklabels=LABELS, cmap='Blues')
plt.xlabel('Predicted'); plt.ylabel('True')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')

# Loss 곡선
train_losses = np.load("train_losses.npy")
valid_losses = np.load("valid_losses.npy")
plt.figure(figsize=(10, 4))
plt.plot(train_losses, label='Train Loss')
plt.plot(valid_losses, label='Valid Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()
plt.title('Training / Validation Loss Curve')
plt.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
print("confusion_matrix.png, loss_curve.png 저장 완료")
