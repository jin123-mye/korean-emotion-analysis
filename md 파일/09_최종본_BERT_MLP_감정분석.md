# 최종본 — BERT 임베딩 + Enhanced MLP 감정 분석 엔진

> 출처: `readme_report_최종.pdf` (2026-06-10 빌드) 를 md로 정리한 최종 문서
> 기존 파이프라인(01~08 문서, kiwi+TF-IDF+MLP, 5클래스)을 **전면 교체**한 버전.
> `06_성능개선_핸드오프.md`의 권장안(사전학습 모델 전환)이 반영됨.

---

## 1. 기존 버전과 달라진 점 요약

| 항목 | 기존 (01~08 문서) | 최종본 (이 문서) |
|------|------------------|----------------|
| 입력 표현 | kiwipiepy 형태소 → TF-IDF 10,000차원 | **BERT CLS 임베딩 768차원** (`KyKim/bert-kor-base`) |
| 감정 클래스 | 5개 (기쁨/슬픔/분노/불안/놀람 — 라벨 통합) | **6개 원본 라벨** (기쁨/당황/분노/불안/상처/슬픔) |
| 모델 | MLP 256→128→64→5, ReLU, Dropout 0.3 | **MLP 1024→256→64→6, LayerNorm+GELU**, Dropout 0.5/0.4/0.2 |
| 손실 함수 | CrossEntropyLoss | CrossEntropyLoss(**label_smoothing=0.05**) |
| 옵티마이저 | Adam (lr=0.001) | **AdamW** (lr=5e-4, weight_decay=5e-4) |
| 스케줄러 | ReduceLROnPlateau | **CosineAnnealingLR** (T_max=500) |
| 배치 / 에포크 | 64 / 최대 100 (ES patience 10) | **512 / 500** (ES patience 15, ※주의사항 참고) |
| 데이터 분할 | 70/15/15 train/valid/test | **8:2 train/valid (Stratified)** — 별도 test 없음 |
| 데이터 규모 | 청킹 후 약 15만 건 | 클린 코퍼스 **약 46,000건+** |
| 입력 파일 | X_*.npz (희소) + y_*.npy | **train_embeddings.npy + train_labels.npy** (밀집 768차원) |
| 추론 | 없음 (evaluate.py 일괄 평가만) | **predict.py — 터미널 인터랙티브 데모** |
| 실행 환경 | 로컬 Mac (mps) | 리눅스 서버 `/root/testAnything/pytorch2/` (CUDA) |

---

## 2. 최종 파이프라인 개요

```
원문 텍스트
   │  (BERT 토크나이저, max_length=64)
   ▼
KyKim/bert-kor-base  ──→  CLS 임베딩 (768차원)
   │
   ▼
EnhancedEmotionMLP (1024 → 256 → 64 → 6)
   │
   ▼
Softmax → 6클래스 확률 (기쁨 / 당황 / 분노 / 불안 / 상처 / 슬픔)
```

- 형태소 분석(kiwi)과 TF-IDF 단계가 완전히 제거됨. BERT 토크나이저가 서브워드(`##`) 단위로 토큰화.
- BERT 본체는 **고정(frozen)** — 임베딩 추출기로만 사용하고 MLP 헤드만 학습 (파인튜닝 아님).
- 라벨은 AI Hub 원본 6감정을 통합 없이 그대로 사용.

### 입력 데이터 파일

| 파일 | 내용 |
|------|------|
| `train_embeddings.npy` | 사전 추출한 BERT CLS 임베딩 (N × 768, float32) |
| `train_labels.npy` | 6클래스 정수 라벨 (N, int64) |

> ⚠️ 임베딩 추출 스크립트(원문 → train_embeddings.npy 생성 코드)는 PDF 섹션 1~3에 해당하는데
> `readme_report_최종.pdf`에는 섹션 4부터만 수록되어 있어 **별도 확인 필요**.

---

## 3. 학습 스크립트 (`train_mlp.py`)

### 학습 설정

| 파라미터 | 값 |
|----------|-----|
| 입력 / 출력 | 768차원 / 6클래스 |
| 손실 함수 | CrossEntropyLoss(label_smoothing=0.05) |
| 옵티마이저 | AdamW (lr=5e-4, weight_decay=5e-4) |
| 스케줄러 | CosineAnnealingLR (T_max=500, eta_min=0.0) |
| 배치 크기 | 512 |
| 에포크 | 500 |
| 분할 | train_test_split(test_size=0.2, stratify, random_state=42) |
| 정규화 | LayerNorm + GELU + Dropout(0.5 / 0.4 / 0.2) |

### 전체 코드

```python
import torch
import torch.nn as nn
import numpy as np
import scipy.sparse as sp
from torch.utils.data import DataLoader, TensorDataset, Dataset
from sklearn.model_selection import train_test_split

Epochs = 500
LR = 5e-4

print('데이터 로딩 중...')
# 저장한 고밀도 고정 임베딩 매트릭스 로드
X_train_raw = np.load('/root/testAnything/pytorch2/train_embeddings.npy').astype(np.float32)
y_train_raw = np.load('/root/testAnything/pytorch2/train_labels.npy').astype(np.int64)

# 코드 내 안전 격리 레이어 배치 (8:2 비율 분할 및 클래스 비율 수호)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_train_raw, y_train_raw,
    test_size=0.2,
    random_state=42,
    stratify=y_train_raw
)

class DenseDataset(Dataset):
    def __init__(self, X_dense, y):
        self.X = X_dense
        self.y = y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        x = self.X[idx].astype(np.float32)
        y = self.y[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

train_loader = DataLoader(DenseDataset(X_train, y_train), batch_size=512, shuffle=True)
valid_loader = DataLoader(DenseDataset(X_valid, y_valid), batch_size=512)

class EnhancedEmotionMLP(nn.Module):
    def __init__(self, input_dim=768, num_classes=6):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.5),

            nn.Linear(1024, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.4),

            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.model(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'사용 장치: {device}')

model = EnhancedEmotionMLP().to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=5e-4)

# CosineAnnealingLR 기반 스케줄러 바인딩 완료
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=Epochs,
    eta_min=0.0
)

class EarlyStopping:
    def __init__(self, patience=15):
        self.patience = patience
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), '/root/testAnything/pytorch2/emotion_model_best.pt')
            return False
        self.counter += 1
        return self.counter >= self.patience

early_stopping = EarlyStopping(patience=15)

print('학습 시작!')
train_losses, valid_losses, valid_accs = [], [], []
for epoch in range(Epochs):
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

    print(f'Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%')

    scheduler.step()

# 가중치 이원화 세이브 아웃풋 배치 완료
torch.save(model.state_dict(), '/root/testAnything/pytorch2/emotion_model.pt')
np.save('train_losses.npy', np.array(train_losses))
np.save('valid_losses.npy', np.array(valid_losses))
np.save('valid_accs.npy', np.array(valid_accs))
print('모델 저장 완료! -> emotion_model.pt / emotion_model_best.pt')
```

> ⚠️ **PDF 원문 코드의 문제점**: `early_stopping`이 정의만 되고 학습 루프에서 **호출되지 않음**.
> 이 코드 그대로면 ① 500 에포크를 전부 돌고 ② best 모델 저장이 EarlyStopping 내부에 있어
> `emotion_model_best.pt`가 생성되지 않음 (predict.py는 이 파일을 로딩하므로 모순).
> 실행 시 루프 안에 아래 두 줄을 추가할 것:
> ```python
>     if early_stopping(avg_val_loss, model):
>         print(f'Early Stopping! (epoch {epoch+1})'); break
> ```

---

## 4. 실시간 추론 인터페이스 (`predict.py`)

학습된 `emotion_model_best.pt`를 BERT와 연결해 터미널에서 문장 입력 → 6클래스 확률을 출력하는 검증 툴.

```python
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "KyKim/bert-kor-base"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 유니크 타겟 클래스 6개 빌딩 매핑
EMOTION_CLASSES = ['기쁨', '당황', '분노', '불안', '상처', '슬픔']

class EnhancedEmotionMLP(nn.Module):
    def __init__(self, input_dim=768, num_classes=6):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.5),

            nn.Linear(1024, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.4),

            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.model(x)

print("모델 및 토크나이저 로딩 중...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval()

mlp_model = EnhancedEmotionMLP(input_dim=768, num_classes=6).to(device)
mlp_model.load_state_dict(torch.load('/root/testAnything/pytorch2/emotion_model_best.pt',
map_location=device))
mlp_model.eval()

print("준비 완료! 대화를 시작합니다.")
print("-" * 50)

while True:
    user_input = input("문장 입력 (종료=q): ").strip()

    if user_input.lower() == 'q':
        print("프로그램을 종료합니다.")
        break

    if not user_input:
        continue

    # 토큰화 형태 시각화 전개 분리
    tokens = tokenizer.tokenize(user_input)
    tokenized_str = " ".join(tokens).replace("##", "")

    inputs = tokenizer(
        user_input,
        add_special_tokens=True,
        max_length=64,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)

    with torch.no_grad():
        bert_outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = bert_outputs.last_hidden_state[:, 0, :]
        logits = mlp_model(cls_embedding)

        # Softmax 통과를 통해 확률 스케일(0~100%)로 직관적 표출
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = np.argmax(probabilities)
    pred_emotion = EMOTION_CLASSES[pred_idx]

    print(f"입력: {user_input}")
    print(f"토큰화: {tokenized_str}")
    print()
    print(f"예측 감정 : {pred_emotion}")
    print()
    print("확률")

    for emotion, prob in zip(EMOTION_CLASSES, probabilities):
        print(f"{emotion:<4} : {prob * 100:.2f}%")

    print("-" * 50)
```

### 실행

```bash
pip3 install torch transformers numpy
python3 predict.py
```

---

## 5. 산출 파일

| 파일 | 내용 |
|------|------|
| `emotion_model.pt` | 최종(마지막 에포크) 모델 |
| `emotion_model_best.pt` | val loss 최저 시점 모델 (predict.py가 사용) |
| `train_losses.npy` / `valid_losses.npy` / `valid_accs.npy` | 에포크별 학습 기록 |

---

## 6. 결론 (PDF 원문 요지)

- AI Hub 정제 대화 문서에서 **46,000건 이상의 클린 코퍼스** 확보.
- 데이터 유실 유발 파일·인코딩 크래시 정제 완료, 스플릿 단계에서 train/valid 완전 격리.
- 단순 임베딩(TF-IDF)을 넘어 전이학습 계열 768차원 표현 + 다중 소프트맥스 확률 출력 추론 엔진 완비.

---

## 7. 주의사항 및 남은 작업

1. **EarlyStopping 미호출 버그** — 3장 코드 블록 하단 참고. 실행 전 반드시 수정.
2. **별도 test셋 없음** — 8:2 valid로만 검증. 기존 파이프라인의 48%(test 기준)와 공정 비교하려면
   동일한 held-out test셋 평가 필요. PDF에는 최종 정확도 수치가 기재되어 있지 않음.
3. **임베딩 추출 코드 미수록** — `train_embeddings.npy` 생성 스크립트(PDF 섹션 1~3 추정)는
   `/root/testAnything/pytorch2/` 서버에만 있음. 인수인계 시 함께 확보할 것.
4. **경로 수정 필요** — 모든 경로가 `/root/testAnything/pytorch2/` 절대경로. 로컬 Mac에서 돌리려면
   경로를 바꾸고 `device`에 `mps` 분기 추가 권장:
   ```python
   device = torch.device('mps' if torch.backends.mps.is_available()
                         else 'cuda' if torch.cuda.is_available() else 'cpu')
   ```
5. **6클래스 vs 5클래스** — 기존 문서(01~08)의 라벨 통합(상처→슬픔, 당황→놀람)을 쓰지 않으므로
   기존 X_*.npz / y_*.npy / tfidf_vectorizer.pkl 과 호환되지 않음. 보고서에 클래스 정의 변경 사유 명시 필요.
