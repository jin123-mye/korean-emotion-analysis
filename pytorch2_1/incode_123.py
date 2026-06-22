import os
import glob
import json
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModel

# ==========================================
# [설정 매트릭스] 전역 글로벌 변수 정의
# ==========================================
RAW_DATA_DIR = "/root/testAnything/pytorch2/"   # 원본 JSON 폴더 경로
MODEL_NAME = "KyKim/bert-kor-base"              # 사용할 BERT 모델 이름
BATCH_SIZE = 64                                 # 💡 NameError 완벽 방어: 배치 사이즈 최상단 고정
MAX_LEN = 64                                    # 문장 토큰 제한 길이

# 연산 디바이스 바인딩 (GPU 가속 가동)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"현재 사용 중인 디바이스: {device}")


# ==========================================
# 1단계: 하드디스크 RAW JSON 긁어모아 파싱하기
# ==========================================
print("\n1️⃣ RAW JSON 데이터 검색 및 AI 허브 맞춤형 파싱 시작...")
json_files = glob.glob(os.path.join(RAW_DATA_DIR, "**/*.json"), recursive=True) + \
             glob.glob(os.path.join(RAW_DATA_DIR, "**/*.JSON"), recursive=True)
json_files = list(set(json_files))
print(f"-> 발견된 총 JSON 파일 개수: {len(json_files)}개")

all_data = []
for file_path in json_files:
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            data = json.load(f)
            
            # 감정 레이블 추출 방어선
            info_block = data.get('info', {})
            if isinstance(info_block, dict):
                emotion = info_block.get('speaker_emotion', '').strip()
            else:
                emotion = data.get('speaker_emotion', '').strip()
            
            if not emotion: emotion = data.get('emotion', '').strip()
            if not emotion: continue 
                
            # 문장 텍스트 추출 방어선
            utterances = data.get('utterances', data.get('sentences', data.get('talk', [])))
            if not utterances and isinstance(info_block, dict):
                utterances = info_block.get('utterances', info_block.get('sentences', []))
                
            if isinstance(utterances, list):
                for talk in utterances:
                    if isinstance(talk, dict):
                        text = talk.get('text', talk.get('sentence', talk.get('body', ''))).strip()
                        if text: all_data.append({'text': text, 'emotion': emotion})
            elif isinstance(data, dict):
                text = data.get('text', data.get('sentence', '')).strip()
                if text: all_data.append({'text': text, 'emotion': emotion})
    except Exception:
        continue

if len(all_data) == 0:
    print("❌ 구조 파싱 재조정이 필요합니다. 문장이 정상적으로 긁히지 않았습니다.")
    exit()


# ==========================================
# 2단계: 판다스 변환 및 데이터 교차오염 박멸 (중복 제거)
# ==========================================
print("\n2️⃣ 판다스 변환 및 문장 기준 중복 100% 제거 가동...")
df = pd.DataFrame(all_data)
df = df.drop_duplicates(subset=['text']).reset_index(drop=True)

# 감정 문자열 -> 정수형 인덱스 맵핑
emotion_mapping = {'기쁨': 0, '슬픔': 1, '분노': 2, '불안': 3, '슬픔': 4}
df['emotion_label'] = df['emotion'].map(emotion_mapping)
df = df.dropna(subset=['emotion_label']).reset_index(drop=True)
df['emotion_label'] = df['emotion_label'].astype(int)

print("📊 최종 정제 완결된 감정별 데이터 분포:")
print(df['emotion'].value_counts())


# ==========================================
# 3단계: 상호 배제 격리 분할 (Train 8 : Valid 2)
# ==========================================
print("\n3️⃣ 연습장(Train)과 모의고사(Valid)를 8:2 황금 비율로 상호 격리 분할...")
# 💡 NameError 완벽 방어: 이제 train_df와 valid_df가 메모리 상에 안전하게 선언됩니다.
train_df, valid_df = train_test_split(
    df, 
    test_size=0.2, 
    random_state=42, 
    stratify=df['emotion_label']
)


# ==========================================
# 4단계: 파이토치 토크나이저 Dataset 클래스 정의
# ==========================================
# 사전학습된 BERT 토크나이저 및 모델 빌드
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval() # 특징 추출 모드로 가동

class EmotionDataset(Dataset):
    def __init__(self, target_df, tokenizer, max_len=64):
        self.texts = target_df['text'].values
        self.labels = target_df['emotion_label'].values
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]
        encoding = self.tokenizer(
            text, add_special_tokens=True, max_length=self.max_len,
            return_token_type_ids=False, padding='max_length',
            truncation=True, return_attention_mask=True, return_tensors='pt',
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


# ==========================================
# 5단계: BERT 고밀도 문맥 엑기스 추출 엔진 함수
# ==========================================
def extract_bert_embeddings(target_df, desc_message):
    dataset = EmotionDataset(target_df, tokenizer, max_len=MAX_LEN)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    features, labels = [], []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc_message):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            batch_labels = batch['label']

            outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
            
            # [CLS] 특수 토큰의 768차원 문맥 벡터만 정밀 축출
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            
            features.append(cls_embeddings)
            labels.append(batch_labels.numpy())
            
    return np.vstack(features), np.concatenate(labels)


# ==========================================
# 6단계: 학습/검증 데이터 개별 임베딩 연산 개시
# ==========================================
print("\n4️⃣ [Train 세트] BERT 임베딩 고밀도 벡터 변환 가동...")
X_train_dense, y_train_label = extract_bert_embeddings(train_df, "Train 임베딩 추출 중")

print("\n5️⃣ [Valid 세트] BERT 임베딩 고밀도 벡터 변환 가동...")
X_valid_dense, y_valid_label = extract_bert_embeddings(valid_df, "Valid 임베딩 추출 중")


# ==========================================
# 7단계: 최종 수치 데이터 (.npy) 영구 격리 저장
# ==========================================
print("\n6️⃣ 최종 수치 매트릭스를 .npy 바이너리 아티팩트로 물리 저장 중...")
# 순수 수치형 배열(float32, int64)로 변환하여 allow_pickle 오류를 철통 방어합니다.
np.save("/root/testAnything/pytorch2/X_train_sion_text_emb.npy", np.array(X_train_dense, dtype=np.float32))
np.save("/root/testAnything/pytorch2/y_train_sion_text_lab.npy", np.array(y_train_label, dtype=np.int64))

np.save("/root/testAnything/pytorch2/X_valid_sion_text_emb.npy", np.array(X_valid_dense, dtype=np.float32))
np.save("/root/testAnything/pytorch2/y_valid_sion_text_lab.npy", np.array(y_valid_label, dtype=np.int64))

print("\n💾 [성공] 모든 파이프라인 빌드가 안전하게 끝났습니다!")
print(f"   - 훈련용 벡터 세트 저장 완결: {X_train_dense.shape} | 정답 레이블: {y_train_label.shape}")
print(f"   - 검증용 벡터 세트 저장 완결: {X_valid_dense.shape} | 정답 레이블: {y_valid_label.shape}")