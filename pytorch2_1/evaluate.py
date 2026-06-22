import torch, numpy as np, scipy.sparse as sp
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from train_model import EmotionMLP

# 모델 로딩
model = EmotionMLP()
model.load_state_dict(torch.load('emotion_model_best.pt'))
model.eval()

# 테스트 데이터
X_test = sp.load_npz('X_test.npz').toarray().astype(np.float32)
y_test = np.load('y_test.npy')
with torch.no_grad():
    preds = model(torch.tensor(X_test)).argmax(1).numpy()

LABELS = ["Joy", "Sadness", "Anger", "Anxiety", "Surprise"]
print(classification_report(y_test, preds, target_names=LABELS))

# Confusion Matrix
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=LABELS, yticklabels=LABELS, cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# Loss 곡선
train_losses = np.load('train_losses.npy')
valid_losses = np.load('valid_losses.npy')
plt.figure(figsize=(10,4))
plt.plot(train_losses, label='Train Loss')
plt.plot(valid_losses, label='Valid Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training / Validation Loss Curve')
plt.savefig('loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()