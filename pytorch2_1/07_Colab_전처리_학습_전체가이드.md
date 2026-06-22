# Google Colab — 전처리부터 학습까지 전체 가이드

---

## 드라이브 폴더 구조

```
Google Drive/
└── emotion_project/
    ├── 01-1.정식개방데이터/
    │   └── Training/
    │       └── 02.라벨링데이터/
    │           ├── TL_01.실내/
    │           └── TL_02.실외/
    ├── 046.공감형 대화/
    │   └── 01-1.정식개방데이터/
    │       └── Training/
    │           └── 02.라벨링데이터/
    │               ├── TL_기쁨_부모자녀,조손/
    │               └── ...
    └── (학습 완료 후 결과 파일들이 여기 저장됨)
```

---

## Colab 실행 순서

> 아래 셀들을 **순서대로** 실행하세요.

---

### 셀 1 — 런타임 GPU 확인 및 드라이브 연결

```python
import torch

# GPU 확인
print("사용 장치:", "GPU ✅" if torch.cuda.is_available() else "CPU ❌ (런타임 > T4 GPU로 변경하세요)")

# 드라이브 연결
from google.colab import drive
drive.mount('/content/drive')
```

> ※ `GPU ❌` 뜨면 상단 메뉴 `런타임 > 런타임 유형 변경 > T4 GPU` 선택 후 다시 실행

---

### 셀 2 — 라이브러리 설치

```python
pip install kiwipiepy
```

---

### 셀 3 — 전처리 (preprocess)

```python
import json, os, re
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = '/content/drive/MyDrive/emotion_project'

EMOTION_MAP = {
    "기쁨": "기쁨", "사랑스러움": "기쁨",
    "슬픔": "슬픔", "상처": "슬픔",
    "화남": "분노", "분노": "분노",
    "두려움": "불안", "불안": "불안",
    "놀라움": "놀람", "당황": "놀람",
    "없음": None, "중립": None,
}

def clean_text(text):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s가-힣]', '', text)
    return text

def load_134_dataset(root_dir):
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.json'):
                continue
            with open(os.path.join(dirpath, fname), 'r', encoding='utf-8') as f:
                data = json.load(f)
            conversations = data.get('Conversation', [])
            if not conversations:
                continue
            emotion_texts = {}
            for conv in conversations:
                text = conv.get('Text', '').strip()
                emotion = EMOTION_MAP.get(conv.get('SpeakerEmotionTarget', '').strip())
                if text and emotion:
                    if emotion not in emotion_texts:
                        emotion_texts[emotion] = []
                    emotion_texts[emotion].append(clean_text(text))
            for emotion, texts in emotion_texts.items():
                combined = ' '.join(texts)
                if len(combined) >= 10:
                    records.append({'text': combined, 'emotion': emotion})
    return records

def load_046_dataset(root_dir):
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.json'):
                continue
            with open(os.path.join(dirpath, fname), 'r', encoding='utf-8') as f:
                data = json.load(f)
            emotion = EMOTION_MAP.get(data.get('info', {}).get('speaker_emotion', '').strip())
            if not emotion:
                continue
            texts = []
            for utt in data.get('utterances', []):
                if utt.get('role') == 'speaker' and utt.get('text', '').strip():
                    texts.append(clean_text(utt['text']))
            combined = ' '.join(texts)
            if len(combined) >= 10:
                records.append({'text': combined, 'emotion': emotion})
    return records

# 로딩
print("134-1 로딩 중...")
records_134 = load_134_dataset(f"{BASE}/01-1.정식개방데이터/Training/02.라벨링데이터")
print(f"  → {len(records_134)}개")

print("046 로딩 중...")
records_046 = load_046_dataset(f"{BASE}/046.공감형 대화/01-1.정식개방데이터/Training/02.라벨링데이터")
print(f"  → {len(records_046)}개")

df = pd.DataFrame(records_134 + records_046)
print(f"\n전체: {len(df)}개")
print(df['emotion'].value_counts())
print(f"\n텍스트 평균 길이: {df['text'].apply(len).mean():.1f}자")

# 클래스 균형 조정
MIN_COUNT = df['emotion'].value_counts().min()
balanced_list = []
for emotion, group in df.groupby('emotion'):
    balanced_list.append(group.sample(min(len(group), MIN_COUNT), random_state=42))
df_balanced = pd.concat(balanced_list).reset_index(drop=True)

print(f"\n균형 조정 후: {len(df_balanced)}개")
print(df_balanced['emotion'].value_counts())

# 분할
train, temp = train_test_split(df_balanced, test_size=0.3, random_state=42, stratify=df_balanced['emotion'])
valid, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp['emotion'])

# 드라이브에 저장
df.to_csv(f"{BASE}/emotion_dataset.csv", index=False, encoding='utf-8-sig')
train.to_csv(f"{BASE}/train.csv", index=False, encoding='utf-8-sig')
valid.to_csv(f"{BASE}/valid.csv", index=False, encoding='utf-8-sig')
test.to_csv(f"{BASE}/test.csv", index=False, encoding='utf-8-sig')
print("\n전처리 완료 및 저장!")
```

---

### 셀 4 — 형태소 분석 + TF-IDF 벡터화

```python
import pickle
import numpy as np
import scipy.sparse as sp
from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import TfidfVectorizer

kiwi = Kiwi()

def tokenize(text):
    try:
        tokens = kiwi.tokenize(text)
        return ' '.join([t.form for t in tokens if t.tag in ('NNG', 'NNP', 'VA', 'VV', 'MAG')])
    except:
        return ''

train = pd.read_csv(f"{BASE}/train.csv")
valid = pd.read_csv(f"{BASE}/valid.csv")
test  = pd.read_csv(f"{BASE}/test.csv")

print("형태소 분석 중... (시간이 걸릴 수 있어요)")
train['tokenized'] = train['text'].astype(str).apply(tokenize)
print("  학습 완료")
valid['tokenized'] = valid['text'].astype(str).apply(tokenize)
print("  검증 완료")
test['tokenized']  = test['text'].astype(str).apply(tokenize)
print("  테스트 완료")

# TF-IDF 벡터화
vectorizer = TfidfVectorizer(max_features=10000, min_df=2)
X_train = vectorizer.fit_transform(train['tokenized'])
X_valid = vectorizer.transform(valid['tokenized'])
X_test  = vectorizer.transform(test['tokenized'])

# 레이블 → 숫자
LABEL_MAP = {'기쁨': 0, '슬픔': 1, '분노': 2, '불안': 3, '놀람': 4}
y_train = train['emotion'].map(LABEL_MAP).values
y_valid = valid['emotion'].map(LABEL_MAP).values
y_test  = test['emotion'].map(LABEL_MAP).values

print(f"\nX_train: {X_train.shape}")
print(f"X_valid: {X_valid.shape}")
print(f"X_test:  {X_test.shape}")

# 드라이브에 저장
sp.save_npz(f"{BASE}/X_train.npz", X_train)
sp.save_npz(f"{BASE}/X_valid.npz", X_valid)
sp.save_npz(f"{BASE}/X_test.npz",  X_test)
np.save(f"{BASE}/y_train.npy", y_train)
np.save(f"{BASE}/y_valid.npy", y_valid)
np.save(f"{BASE}/y_test.npy",  y_test)
with open(f"{BASE}/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n벡터화 완료 및 저장!")
```

---

### 셀 5 — MLP 모델 학습

```python
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn

X_train_t = torch.tensor(X_train.toarray().astype(np.float32))
X_valid_t = torch.tensor(X_valid.toarray().astype(np.float32))
y_train_t = torch.tensor(y_train.astype(np.int64))
y_valid_t = torch.tensor(y_valid.astype(np.int64))

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
valid_loader = DataLoader(TensorDataset(X_valid_t, y_valid_t), batch_size=64)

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
print(f"사용 장치: {device}")

model = EmotionMLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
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
            torch.save(model.state_dict(), f'{BASE}/emotion_model_best.pt')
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

# 저장
torch.save(model.state_dict(), f'{BASE}/emotion_model.pt')
np.save(f'{BASE}/train_losses.npy', np.array(train_losses))
np.save(f'{BASE}/valid_losses.npy', np.array(valid_losses))
np.save(f'{BASE}/valid_accs.npy',   np.array(valid_accs))
print("\n학습 완료 및 저장!")
```

---

### 셀 6 — 성능 평가

```python
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

model.load_state_dict(torch.load(f'{BASE}/emotion_model_best.pt'))
model.eval()

X_test_t = torch.tensor(X_test.toarray().astype(np.float32))
y_test_arr = y_test

with torch.no_grad():
    preds = model(X_test_t.to(device)).argmax(1).cpu().numpy()

LABELS = ['기쁨', '슬픔', '분노', '불안', '놀람']
print(classification_report(y_test_arr, preds, target_names=LABELS))

# Confusion Matrix
cm = confusion_matrix(y_test_arr, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d',
    xticklabels=LABELS, yticklabels=LABELS, cmap='Blues')
plt.title('Confusion Matrix')
plt.savefig(f'{BASE}/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# Loss 곡선
train_losses_arr = np.load(f'{BASE}/train_losses.npy')
valid_losses_arr = np.load(f'{BASE}/valid_losses.npy')
plt.figure(figsize=(10, 4))
plt.plot(train_losses_arr, label='Train Loss')
plt.plot(valid_losses_arr, label='Valid Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Training / Validation Loss Curve')
plt.savefig(f'{BASE}/loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()
```

---

## 최종 산출 파일 (드라이브에 저장)

```
emotion_project/
├── train.csv / valid.csv / test.csv
├── X_train.npz / X_valid.npz / X_test.npz
├── y_train.npy / y_valid.npy / y_test.npy
├── tfidf_vectorizer.pkl
├── emotion_model.pt
├── emotion_model_best.pt
├── train_losses.npy / valid_losses.npy / valid_accs.npy
├── confusion_matrix.png
└── loss_curve.png
```

---

## 주의사항

- 셀은 반드시 **위에서 아래 순서**로 실행하세요
- 셀 1에서 `GPU ✅` 확인 후 진행하세요
- `BASE` 경로의 폴더명이 다르면 맨 위 `BASE` 변수만 수정하면 돼요
- Colab 세션이 끊기면 셀 1부터 다시 실행해야 해요 (드라이브 데이터는 유지됨)
