import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

# ==========================================
# [토막 1] 연산 디바이스 설정
# ==========================================
# 엔비디아 GPU 가속 엔진이 존재하면 cuda를, 없으면 CPU를 연산 장치로 바인딩합니다.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"현재 사용 중인 디바이스: {device}")


# ==========================================
# [토막 2] 사전학습된 한국어 전용 BERT 모델 로드
# ==========================================
# 대량의 한국어 텍스트로 사전 훈련되어 문맥 이해도가 매우 높은 KyKim의 BERT 모델을 세팅합니다.
MODEL_NAME = "KyKim/bert-kor-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval()  # 중요: 가중치 백프로퍼게이션(업데이트)을 끄고 순수한 문장 '특징 추출' 모드로 가동합니다.


# ==========================================
# [토막 3] 파이토치 전용 텍스트 토크나이징 파이프라인(Dataset) 정의
# ==========================================
# 글자 형태의 문장을 쪼개어 BERT가 받아먹을 수 있는 숫자형 토큰 ID와 마스크 패딩 배열로 변환하는 포장지입니다.
class EmotionDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=64):
        self.texts = df['text'].values               # 문장 글자 리스트 추출
        self.labels = df['emotion_label'].values     # 정수형 감정 정답 번호표 리스트 추출
        self.tokenizer = tokenizer                   # 사전 탑재된 토크나이저 바인딩
        self.max_len = max_len                       # 문장의 최대 길이 제한 규격 (64단어 토큰)

    def __len__(self):
        # 데이터프레임의 총 행 개수를 파이토치 데이터로더에게 보고합니다.
        return len(self.texts)

    def __getitem__(self, item):
        # 데이터로더 트럭이 호출하면 해당 인덱스의 문장을 끄집어내어 토크나이징을 실시간 수행합니다.
        text = str(self.texts[item])
        label = self.labels[item]

        # 💡 토크나이저 핵심 옵션 해설
        # - padding='max_length': 문장이 64자보다 짧으면 빈 공간을 0으로 빽빽하게 채워 규격을 통일합니다.
        # - truncation=True: 문장이 64자보다 길면 뒷부분을 과감하게 칼같이 잘라냅니다.
        # - return_tensors='pt': 넘파이가 아니라 파이토치가 요구하는 텐서(Tensor) 형식으로 즉시 구워냅니다.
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

        # 배치 형태로 정렬할 수 있도록 1차원으로 납작하게 펴서(flatten()) 딕셔너리로 래핑 반환합니다.
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


# ==========================================
# [토막 4] 데이터셋 로드 및 배치 추출 핵심 엔진 정의
# ==========================================
# 대량의 데이터를 배치별로 돌려 768차원 넘파이 행렬로 일괄 수축/변환하는 핵심 가동 함수입니다.
def extract_bert_embeddings(csv_path, batch_size=64):
    # 1. 중복 없이 완벽 전처리된 청정 CSV 파일을 디스크에서 읽어옵니다.
    df = pd.read_csv(csv_path)
    print(f"\n📂 [{csv_path.split('/')[-1]}] 로드 완료 -> 총 문장 수: {len(df)}개")
    
    # 2. 파이토치 전용 포장 데이터셋과 묶음 트럭(DataLoader)을 순차 조립합니다.
    # 데이터 오염을 막고 순서대로 매핑을 보존하기 위해 임베딩 추출 시 shuffle은 무조건 False로 고정합니다.
    dataset = EmotionDataset(df, tokenizer, max_len=64)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    features = []
    labels = []
    
    # torch.no_grad(): 임베딩 추출 시 미분 메모리 역전파 기록장치를 완전히 차단하여 GPU 터짐 현상을 예방합니다.
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="BERT 고밀도 문맥 엑기스 추출 중"):
            # 미분 연산 장치(GPU 가속기) 위로 숫자 덩어리들을 업로드합니다.
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            batch_labels = batch['label']

            # 거대 BERT 신경망 통과 -> [배치사이즈, 64토큰, 768차원 특징벡터] 덩어리 출력
            outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
            
            # 💡 [CLS] 토큰 벡터 추출 비밀
            # BERT는 문장 전체의 종합 감정 맥락 엑기스를 무조건 첫 번째 방(인덱스 0번)인 [CLS]라는 특수 토큰 뉴런에 모아놓습니다.
            # 이 0번 인덱스의 768차원 실수 벡터만 쏙 뽑아내어 CPU 메모리로 가져온 뒤 넘파이 배열로 변환합니다.
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            
            features.append(cls_embeddings)
            labels.append(batch_labels.numpy())
            
    # 각각의 배치 단위 배열들을 수직/수평으로 완벽하게 병합하여 단 하나의 거대한 넘파이 매트릭스로 통합합니다.
    final_features = np.vstack(features)
    final_labels = np.concatenate(labels)
    
    return final_features, final_labels


# ==========================================
# [토막 5] 훈련 데이터와 검증 데이터 독립 추출 연산 개시
# ==========================================
# 교집합 0%의 청정 분리 상태를 유지하기 위해 함수를 각각 독립 실행합니다.
BATCH_SIZE = 64

print("\n🚀 [1단계] 학습용 데이터셋(Train) 임베딩 굽기 가동")
X_train_dense, y_train_label = extract_bert_embeddings("/root/testAnything/pytorch2/clean_train_data.csv", batch_size=BATCH_SIZE)

print("\n🚀 [2단계] 검증용 데이터셋(Valid) 임베딩 굽기 가동")
X_valid_dense, y_valid_label = extract_bert_embeddings("/root/testAnything/pytorch2/clean_valid_data.csv", batch_size=BATCH_SIZE)


# ==========================================
# [토막 6] 최종 수치 파일(.npy) 하드디스크 격리 저장
# ==========================================
# 이제 파일 내부에는 파이썬 글자나 딕셔너리 객체가 단 1%도 섞이지 않은 '순수한 숫자형 float32 매트릭스'만 남게 됩니다.
# 향후 train_model_new.py 실행 시 넘파이 allow_pickle 에러가 원천 방어되는 최종 산출물 구역입니다.
np.save("/root/testAnything/pytorch2/X__train_emb.npy", np.array(X_train_dense, dtype=np.float32))
np.save("/root/testAnything/pytorch2/y__train_lab.npy", np.array(y_train_label, dtype=np.int64))

np.save("/root/testAnything/pytorch2/X__valid_emb.npy", np.array(X_valid_dense, dtype=np.float32))
np.save("/root/testAnything/pytorch2/y__valid_lab.npy", np.array(y_valid_label, dtype=np.int64))

print("\n💾 모든 고밀도 수치 행렬 변환 완료! 파이토치 최적화 데이터셋 빌드가 완벽히 끝났습니다.")
print(f"   - Train 행렬 크기: {X_train_dense.shape} | 레이블 크기: {y_train_label.shape}")
print(f"   - Valid 행렬 크기: {X_valid_dense.shape} | 레이블 크기: {y_valid_label.shape}")