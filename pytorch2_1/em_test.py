import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModel

# 1. 설정 및 클래스 정의
MODEL_NAME = "KyKim/bert-kor-base"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 앞서 사용했던 클래스 목록 (LabelEncoder에 의해 정렬되었던 순서 그대로 배치해야 합니다)
EMOTION_CLASSES = ['기쁨', '당황', '분노', '불안', '상처', '슬픔']

# 기존 주신 MLP 구조 그대로 정의 (가중치를 정상적으로 로드하기 위함)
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

# 2. 모델 및 토크나이저 로드
print("모델 및 토크나이저 로딩 중...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert_model.eval()

# 저장된 가중치 경로 지정 (가장 좋았던 모델 가중치 로드)
mlp_model = EnhancedEmotionMLP(input_dim=768, num_classes=6).to(device)
mlp_model.load_state_dict(torch.load('/root/testAnything/pytorch2/emotion_model_best.pt', map_location=device))
mlp_model.eval()

print("준비 완료! 대화를 시작합니다.")
print("-" * 50)

# 3. 실시간 입력 및 예측 루프
while True:
    user_input = input("문장 입력 (종료=q): ").strip()
    
    if user_input.lower() == 'q':
        print("프로그램을 종료합니다.")
        break
    
    if not user_input:
        continue
        
    # 토큰화 결과 화면 출력용 (BERT 토크나이저가 단어를 어떻게 쪼갰는지 보여줌)
    tokens = tokenizer.tokenize(user_input)
    tokenized_str = " ".join(tokens).replace("##", "") # 의미 파악을 위해 ## 조각 기호 제거
    
    # BERT 임베딩 추출을 위한 전처리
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
        # 1) BERT로 문장 임베딩(CLS 토큰 벡터) 추출
        bert_outputs = bert_model(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = bert_outputs.last_hidden_state[:, 0, :]
        
        # 2) MLP 분류기에 통과시켜 로짓(Logits) 계산
        logits = mlp_model(cls_embedding)
        
        # 3) Softmax를 취해 총합이 1(100%)이 되는 확률값으로 변환
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        
    # 4) 가장 높은 확률을 가진 감정 인덱스 추출
    pred_idx = np.argmax(probabilities)
    pred_emotion = EMOTION_CLASSES[pred_idx]
    
    # 5) 결과 양식 출력
    print(f"입력: {user_input}")
    print(f"토큰화: {tokenized_str}")
    print()
    print(f"예측 감정 : {pred_emotion}")
    print()
    print("확률")
    for emotion, prob in zip(EMOTION_CLASSES, probabilities):
        print(f"{emotion:<4} : {prob * 100:.2f}%")
        
    print("-" * 50)