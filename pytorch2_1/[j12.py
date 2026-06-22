import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# [설정 및 하이퍼파라미터]
# ==========================================
CSV_PATH = '/root/testAnything/pytorch2/emotion_dataset.csv'
MODEL_NAME = 'kykim/bert-kor-base'  # 한국어 텍스트 임베딩 모델
EMBED_BATCH_SIZE = 64              # 임베딩 추출 시 배치 크기
TRAIN_BATCH_SIZE = 512             # MLP 학습 시 배치 크기
Epochs = 500
LR = 5e-4

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치(Device): {device}")


# ==========================================
# 1. 원본 CSV 로드 및 라벨 정제
# ==========================================
print("\n[Step 1] CSV 데이터 로딩 및 라벨 정제 중...")
df = pd.read_csv(CSV_PATH)

# 만약 CSV의 컬럼명이 다르면 실제 컬럼명에 맞게 ['text', 'label'] 부분을 수정하세요.
# 예: 데이터의 첫 번째 컬럼이 문장이고, 두 번째 컬럼이 감정인 경우 강제 지정
if 'text' not in df.columns or 'label' not in df.columns:
    print(f"-> 안내: 기존 컬럼 {list(df.columns)}을 [text, label]로 매핑합니다.")
    df.columns = ['text', 'label'] + list(df.columns[2:])

# 결측치 제거 및 타입 변환
df = df.dropna(subset=['text', 'label'])
df['text'] = df['text'].astype(str)
df['label'] = df['label'].astype(str).str.strip()

# 문자열 라벨을 0번부터 순서대로 깔끔하게 숫자 인코딩 (중복/꼬임 원천 차단)
le = LabelEncoder()
df['encoded_label'] = le.fit_transform(df['label'])

print("--- [최종 확인된 라벨 매핑 정보] ---")
for idx, class_name in enumerate(le.classes_):
    print(f" 클래스 {idx} : {class_name}")
num_classes = len(le.classes_)
print(f"총 클래스 개수(num_classes): {num_classes}")
print("------------------------------------")


# ==========================================
# 2. 토크나이저 및 HuggingFace BERT 모델 로드
# ==========================================
print(f"\n[Step 2] 사전 학습된 임베딩 모델 로드 중: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
embed_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
embed_model.eval()


# ==========================================
# 3. 실시간 문장 임베딩 추출
# ==========================================
texts = df['text'].tolist()
labels = df['encoded_label'].tolist()
all_embeddings = []

print("\n[Step 3] 문장 고품질 임베딩 텐서 변환 시작...")
with torch.no_grad():
    for i in tqdm(range(0, len(texts), EMBED_BATCH_SIZE)):
        batch_texts = texts[i:i+EMBED_BATCH_SIZE]
        
        inputs = tokenizer(
            batch_texts, 
            padding=True, 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        ).to(device)
        
        outputs = embed_model(**inputs)
        
        # 문장의 전체 맥락을 담은 [CLS] 토큰 위치의 벡터 추출
        cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu()
        all_embeddings.append(cls_embeddings)

# 수치 데이터 결합
X_all = torch.cat(all_embeddings, dim=0).float()
y_all = torch.tensor(labels, dtype=torch.long)


# ==========================================
# 4. Train / Valid 데이터셋 분할 (8:2 비율) 및 로더 구축
# ==========================================
print("\n[Step 4] 데이터셋 분할 및 DataLoader 구축 중...")
dataset_size = len(X_all)
train_size = int(dataset_size * 0.8)

X_train, X_valid = X_all[:train_size], X_all[train_size:]
y_train_tensor, y_valid_tensor = y_all[:train_size], y_all[train_size:]

input_dim = X_train.shape[1]
print(f"-> 총 데이터: {dataset_size}개 (Train: {len(X_train)}, Valid: {len(X_valid)})")
print(f"-> 입력 임베딩 차원(input_dim): {input_dim}")

train_loader = DataLoader(TensorDataset(X_train, y_train_tensor), batch_size=TRAIN_BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(TensorDataset(X_valid, y_valid_tensor), batch_size=TRAIN_BATCH_SIZE)


# ==========================================
# 5. 감정 분류용 MLP 모델 정의 (가변 차원 대응)
# ==========================================
class EnhancedEmotionMLP(nn.Module):
    def __init__(self, input_dim, num_classes):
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

model = EnhancedEmotionMLP(input_dim=input_dim, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05) 

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4) 
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Epochs, eta_min=0.0)


# ==========================================
# 6. Early Stopping 클래스 정의
# ==========================================
class EarlyStopping:
    def __init__(self, patience=15): 
        self.ptience = patience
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


# ==========================================
# 7. 본격적인 학습 루프 시작
# ==========================================
print('\n[Step 5] 감정 분류 MLP 모델 학습 시작!')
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
    
    print(f'Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} '
          f'| Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%')
    
    scheduler.step()
    
    # 조석 해제 시 얼리 스토핑 동작 활성화 가능
    # if early_stopping(avg_val_loss, model):
    #     print(f'Early Stopping! (epoch {epoch+1})')
    #     break
  
# ==========================================
# 8. 모델 및 평가지표 결과 저장
# ==========================================
print('\n[Step 6] 결과 저장 중...')
torch.save(model.state_dict(), '/root/testAnything/pytorch2/emotion_model.pt')
np.save('train_losses.npy', np.array(train_losses))
np.save('valid_losses.npy', np.array(valid_losses))
np.save('valid_accs.npy', np.array(valid_accs))
print('모든 작업 완료! -> 에러 없이 정상적으로 모델이 최적화 및 저장되었습니다.')