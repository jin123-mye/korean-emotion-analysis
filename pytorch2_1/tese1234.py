import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

# 1. 디바이스 설정 (GPU가 있으면 GPU 사용, 없으면 CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"현재 사용 중인 디바이스: {device}")

# 2. 전처리된 데이터 로드
train_df = pd.read_csv("/root/testAnything/pytorch2/train_data.csv")
print(f"로드된 데이터 개수: {len(train_df)}개")

# 3. 한국어 성능이 우수한 사전학습된 BERT 모델 및 토크나이저 로드
MODEL_NAME = "KyKim/bert-kor-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval()  # 임베딩 추출 모드 (가중치 업데이트 안 함)

# 4. PyTorch Dataset 정의
class EmotionDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=64):
        self.texts = df['text'].values
        self.labels = df['emotion_label'].values
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        # 텍스트를 BERT가 이해할 수 있는 토큰 ID와 어텐션 마스크로 변환
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

# 5. DataLoader 생성 (메모리 확보를 위해 배치 사이즈 조절)
BATCH_SIZE = 64
dataset = EmotionDataset(train_df, tokenizer, max_len=64)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# 6. 문장 임베딩 추출 
# (BERT의 [CLS] 토큰 위치의 출력 벡터를 문장 전체의 대표 임베딩으로 사용합니다)
features = []
labels = []

print("\n🚀 BERT 임베딩 벡터 추출을 시작합니다...")
with torch.no_grad():  # 그래디언트 계산 비활성화 (속도 향상 및 메모리 절약)
    for batch in tqdm(dataloader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        batch_labels = batch['label']

        # BERT 모델 통과
        outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
        
        # outputs[0] 또는 outputs.last_hidden_state 구조: [배치사이즈, 문장길이, 768]
        # 이 중 첫 번째 토큰인 [CLS] 토큰의 벡터([:, 0, :])가 문장 전체의 의미를 담은 임베딩입니다.
        cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        features.append(cls_embeddings)
        labels.append(batch_labels.numpy())
 
# 리스트를 하나의 거대한 넘파이 배열로 병합
final_features = np.vstack(features)
final_labels = np.concatenate(labels)

print("\n✅ 임베딩 추출 완료!")
print(f"최종 임베딩 행렬 크기 (문장 수, 벡터 차원): {final_features.shape}")
print(f"최종 레이블 배열 크기: {final_labels.shape}")

# 7. 나중에 언제든 쓸 수 있도록 임베딩 결과 저장 (.npy 포맷)
np.save("/root/testAnything/pytorch2/train_embeddings.npy", final_features)
np.save("/root/testAnything/pytorch2/train_labels.npy", final_labels)
print("💾 'train_embeddings.npy'와 'train_labels.npy'로 저장이 완료되었습니다.")