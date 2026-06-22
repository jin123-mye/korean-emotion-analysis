import os
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

# 1. GPU 장치 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"현재 사용 중인 연산 디바이스: {device}")

# 2. 사전 학습된 한국어 BERT 모델 및 토크나이저 로드
MODEL_NAME = "KyKim/bert-kor-base"
print(f"HuggingFace {MODEL_NAME} 로딩 중...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval() # 특징 추출 전용이므로 평가 모드로 고정

# 3. PyTorch 전용 데이터셋 정의
class EmotionDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=64):
        self.texts = df['text'].values
        self.labels = df['emotion_label'].values
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self): 
        return len(self.texts)

    def __getitem__(self, item):
        # 래퍼 에러 방지를 위해 인스턴스 직접 호출(__call__) 사용
        encoding = self.tokenizer(
            str(self.texts[item]),
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'ids': encoding['input_ids'].flatten(),
            'mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.labels[item], dtype=torch.long)
        }

# 4. 루프 반복 처리를 위한 임베딩 추출 함수 구현
def extract_and_save_embeddings(csv_path, save_features_path, save_labels_path):
    if not os.path.exists(csv_path):
        print(f"❌ 에러: {csv_path} 파일이 없습니다. 1단계 전처리를 먼저 확인하세요.")
        return

    # 파일 읽기
    df = pd.read_csv(csv_path)
    dataset = EmotionDataset(df, tokenizer, max_len=64)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
    
    features = []
    labels = []
    
    file_name = os.path.basename(csv_path)
    print(f"\n📦 [{file_name}] 추출 타겟팅 데이터 수: {len(df)}개")
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"BERT 임베딩 매트릭스 변환 ({file_name})"):
            input_ids = batch['ids'].to(device)
            attention_mask = batch['mask'].to(device)
            batch_labels = batch['label']
            
            # BERT 순전파 연산
            outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
            
            # 문맥이 압축된 [CLS] 토큰 위치(0번 인덱스)의 768차원 임베딩 추출
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            
            features.append(cls_embeddings)
            labels.append(batch_labels.numpy())
            
    # 고밀도 행렬 수직 결합 및 물리 아티팩트 파일 저장
    final_features = np.vstack(features)
    final_labels = np.concatenate(labels)
    
    np.save(save_features_path, final_features)
    np.save(save_labels_path, final_labels)
    print(f"💾 {file_name} -> 훈련용 파일로 독립 인코딩 세이브 완료!")
    print(f"   - 임베딩 차원: {final_features.shape} | 레이블 차원: {final_labels.shape}")

# 5. [실행 구역] Train 데이터셋과 Valid 데이터셋 각각 분리 추출 가동
print("\n🔥 [데이터 격리형 전이학습 파이프라인] BERT 임베딩 추출을 시작합니다.")

# (A) 훈련셋 독립 추출
extract_and_save_embeddings(
    csv_path="/root/testAnything/pytorch2/clean_train_data.csv",
    save_features_path="/root/testAnything/pytorch2/X_train_emb.npy",
    save_labels_path="/root/testAnything/pytorch2/y_train_lab.npy"
)

# (B) 검증셋 독립 추출
extract_and_save_embeddings(
    csv_path="/root/testAnything/pytorch2/clean_valid_data.csv",
    save_features_path="/root/testAnything/pytorch2/X_valid_emb.npy",
    save_labels_path="/root/testAnything/pytorch2/y_valid_lab.npy"
)

print("\n✨ 모든 데이터셋의 BERT 전이 임베딩 매핑 과정이 완료되었습니다.")
print("이제 겹침 현상이 완벽하게 해결되었으므로, 다음 단계인 MLP 학습(train_mlp.py)을 돌리시면 됩니다!")