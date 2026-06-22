import torch
import torch.nn as nn
import numpy as np
import scipy.sparse as sp
from torch.utils.data import DataLoader, TensorDataset, Dataset

# ==========================================
# [토막 1] 글로벌 제어 파라미터 정의
# ==========================================
# 딥러닝 엔진의 훈련 주기와 속도를 결정하는 절대적인 기준 상수입니다.
Epochs = 500       # 준비된 문제집 전체를 총 몇 번 반복 학습(500회독)할 것인가 설정
LR = 3e-4          # 학습률(Learning Rate): 에러를 발견했을 때 가중치를 한 번에 얼마나 크게 갱신할 것인가 (0.0005)

print('데이터 로딩 중...')

# ==========================================
# [토막 2] 하드디스크에서 넘파이 데이터셋 로드
# ==========================================
# 💡 피드백 반영: Train과 Valid의 경로를 분리하여 상호 교집합(데이터 오염)을 물리적으로 차단했습니다.
# .astype()은 그래픽카드(GPU) 연산장치가 막힘없이 행렬곱을 수행하도록 정밀도 규격(소수점/정수형)을 강제 일치시킵니다.
X_train = np.load('/root/testAnything/pytorch2/X_train__text_emb.npy').astype(np.float32) # 학습용 문제지 (768차원 고밀도 BERT 벡터)
y_train = np.load('/root/testAnything/pytorch2/y_train___text_lab.npy').astype(np.int64)   # 학습용 정답지 (0~5 정수 레이블)

X_valid = np.load('/root/testAnything/pytorch2/X_valid__text_emb.npy').astype(np.float32) # 검증용 시험지 (독립 격리 필수 구간)
y_valid = np.load('/root/testAnything/pytorch2/y_valid___text_lab.npy').astype(np.int64)   # 검증용 정답지 (0~5 정수 레이블)

print(f"   - 학습용 세트 (Train) : {X_train.shape} | 레이블: {y_train.shape}")
print(f"   - 검증용 세트 (Valid) : {X_valid.shape} | 레이블: {y_valid.shape}")


# ==========================================
# [토막 3] 파이토치 전용 커스텀 데이터셋 구축
# ==========================================
# {단어벡터, 정답}의 기본 구조를 파이토치 학습기가 실시간으로 인덱싱할 수 있도록 규격을 포장하 는 클래스입니다.
class DenseDataset(Dataset):
    def __init__(self, X_dense, y):
        # 넘파이로 로드된 대용량 원본 행렬 데이터를 클래스 내부 멤버 변수에 안전하게 할당합니다.
        self.X = X_dense
        self.y = y

    def __len__(self):
        # 행(Row)의 총개수를 반환하여, 파이토치가 전체 데이터 범위를 명확히 인지하도록 돕습니다.
        return self.X.shape[0]

    def __getitem__(self, idx):
        # 데이터로더 트럭이 호출하면 해당 인덱스(idx)의 단어 벡터와 정답을 파이토치 표준 '텐서(Tensor)'로 구워냅니다.
        # 고밀도 임베딩 배열 특성에 맞춰 squeeze나 view 처리를 생략하고 안정적인 소수점/정수 규격 텐서로 즉시 공유합니다.
        x = self.X[idx].astype(np.float32)
        y = self.y[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


# ==========================================
# [토막 4] 데이터로더(DataLoader) 트럭 바인딩
# ==========================================
# 데이터셋 포장지를 묶어 BATCH_SIZE(512개) 단위로 쪼개서 그래픽카드로 쉬지 않고 실어 나르는 공급책입니다.
# 💡 shuffle=True: 학습용은 순서를 외우는 꼼수를 차단하기 위해 매 회독(Epoch)마다 문제 순서를 완전히 뒤섞습니다.
# 💡 shuffle=False(기본값): 검증용은 고정된 상태에서의 정량 실력을 측정해야 하므로 섞지 않고 풉니다.
train_loader = DataLoader(DenseDataset(X_train, y_train), batch_size=512, shuffle=True)
valid_loader = DataLoader(DenseDataset(X_valid, y_valid), batch_size=512)


# ==========================================
# [토막 5] 다층 퍼셉트론(MLP) 신경망 아키텍처 정의
# ==========================================
# 768차원의 문장 맥락 정보를 입력받아 심층 레이어를 거치며 최종 6개 감정의 예측 점수(Logits)로 응축시키는 뼈대입니다.
class EnhancedEmotionMLP(nn.Module):
    def __init__(self, input_dim=768, num_classes=6):
        super().__init__()
        # nn.Sequential은 상자 내부에 기술된 인공신경망 층들을 위에서 아래로 순차 통과시키는 연산 파이프라인입니다.
        # self.model = nn.Sequential(
        #     # [Layer 1] 입력 및 특징 공간 대형 확장
        #     nn.Linear(input_dim, 1024), # 768차원의 촘촘한 BERT 입력을 1024차원의 대형 특징 공간으로 확장 전개
        #     nn.LayerNorm(1024),         # 레이어 정규화: 잘못한 애만 콕 집어 혼내듯 개별 뉴런 단위 출력 분산 제어 (학습 안정성 극대화)
        #     nn.GELU(),                  # 활성화 함수: 음수 영역을 끊지 않고 부드러운 곡선으로 살려 미세한 감정 맥락 왜곡 학습 가능
        #     nn.Dropout(0.5),            # 과적합 방지: 뉴런의 절반(50%)을 무작위로 소멸시켜 특정 키워드 암기 현상을 완벽히 격리

        #     # [Layer 2] 중간 표현 압축 구간
        #     nn.Linear(1024, 512),       # 확장했던 1024차원의 정보를 감정 분류용 256차원 핵심 특징으로 1차 압축
        #     nn.LayerNorm(512),          # 압축 과정에서 신호 수치가 튀지 않도록 레이어노름 재배치
        #     nn.GELU(),                  # 비선형 액티베이션 가동
        #     nn.Dropout(0.4),            # 과적합 방지: 이번 층에서는 뉴런의 40%를 무작위로 끄고 학습

        #     # [Layer 3] 심층 엑기스 정제 구간
        #     nn.Linear(512, 256),         # 너무 깊어서 수렴이 안 되는 현상을 방지하도록 64차원으로 깔끔하게 재정리
        #     nn.GELU(),                  # 활성화 함수 통과
        #     nn.Dropout(0.3),            # 과적합 방지: 최종 출력 직전 20% 뉴런 유연하게 제한

        #     # [Layer 4] 최종 6개 감정 분류 출력
        #     nn.Linear(256, num_classes)
        # )
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.1),

            nn.Linear(64, num_classes)
        )
        
    def forward(self, x):
        # 데이터가 모델에 진입했을 때 Sequential 규칙에 따라 순방향 연산 처리를 수행하는 관문입니다.
        return self.model(x)


# ==========================================
# [토막 6] 가속 연산 디바이스 및 최적화 도구 셋팅
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # GPU 가속기가 존재하면 cuda, 없으면 cpu 자동 매핑
print(f'사용 장치: {device}')

model = EnhancedEmotionMLP().to(device) # 우리가 설계한 MLP 모델을 지정 연산 장치(GPU) 메모리 공간에 장착

# 손실함수: label_smoothing=0.05 옵션을 탑재하여 모델이 정답 확률을 100%로 독단하는 오버피팅 현상을 강력 방어
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

# 최적화 알고리즘: Adam에서 한 단계 개선되어 강력한 L2 규제(weight_decay=5e-4)를 가중치에 직접 먹이는 AdamW 엔진 가동
# 💡 가중치가 비정상적으로 비대해지는 선을 직선으로 그어 억제함으로써 과적합을 방지하고 유연함을 유지합니다.
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)

# 학습률 스케줄러: Cosine 그래프 궤적에 따라, 초반에는 과감하게 학습하다가 후반 회독으로 갈수록 미세 정밀 튜닝하도록 제어
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Epochs, eta_min=0.0)


# ==========================================
# [토막 7] 스냅샷 저장을 위한 조기 종료 객체 정의
# ==========================================
class EarlyStopping:
    def __init__(self, patience=15):
        self.patience = patience # 모의고사 점수가 안 좋아질 때 진득하게 기다려줄 최대 연속 횟수 (15회)
        self.counter = 0         # 실시간으로 성적이 나빠진 연속 횟수를 카운트하는 계측기
        self.best_loss = float('inf') # 역대 최고로 낮았던 오답률 점수 (초기는 무한대값 지정)

    def __call__(self, val_loss, model):
        # 매 회독(Epoch)이 끝날 때마다 현재 모의고사 점수를 전달받아 채점합니다.
        if val_loss < self.best_loss:
            # 대성공: 역대 최고 기록을 경신했다면 오답률을 갱신하고 카운터 초기화
            self.best_loss = val_loss
            self.counter = 0
            # 💡 이때 가장 시험을 잘 본 훌륭한 순간의 뉴런 가중치 매트릭스 정보를 파일로 안전하게 백업합니다.
            torch.save(model.state_dict(), '/root/testAnything/pytorch2/emotion_model_best.pt')
            return False
        # 성적 경신 실패: 오답률이 높아졌다면 카운터 1 증가
        self.counter += 1
        return self.counter >= self.patience
    
early_stopping = EarlyStopping(patience=15)


# ==========================================
# [토막 8] 본격적인 메인 학습 및 검증 루프 엔진 가동
# ==========================================
print('학습 시작!')
# 추후 에포크별 성장 곡선 시각화 분석을 위해 수치를 누적 보관하는 파이썬 리스트 공간입니다.
train_losses, valid_losses, valid_accs = [], [], []

for epoch in range(Epochs):
    # --------------------------------------
    # 1. 훈련 단계 (Train Mode)
    # --------------------------------------
    model.train() # 모델에게 "지금부터 공부 시간이야! 아까 정의한 드롭아웃이랑 레이어노름 전부 정상 가동해!" 선언
    total_loss = 0
    
    for X_batch, y_batch in train_loader:
        # 512개 묶음 배치 데이터를 연산 가속 장치(GPU) 메모리로 업로드
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        
        optimizer.zero_grad()                  # 새 문장을 풀기 전, 이전 연산에서 역전파되어 남아있던 기울기 값을 0으로 밀어버림
        loss = criterion(model(X_batch), y_batch) # 순전파(Forward)로 문제를 풀게 한 뒤, 실제 정답과 대조하여 현재 오답 손실량 계산
        loss.backward()                        # 역전파(Backward): 계산된 손실 정보를 바탕으로 각 뉴런이 수정되어야 할 에러 기울기 추적
        optimizer.step()                       # 최적화 실행: AdamW 공식 가이드라인에 따라 모델 내부 뉴런 가중치들을 진짜 한 걸음 수정
        total_loss += loss.item()              # 한 에포크 동안의 누적 학습 오답량을 더해나감
        
    avg_train_loss = total_loss / len(train_loader) # 데이터 전체를 1회독 완료했으므로 평균 훈련 손실값 산출

    # --------------------------------------
    # 2. 검증 단계 (Validation Mode)
    # --------------------------------------
    model.eval() # 모델에게 "지금부터 실전 모의고사 시험이야! 가중치 고정하고 실력 평가니까 드롭아웃 기능은 싹 다 꺼!" 지시
    val_loss, correct, total = 0, 0, 0
    
    # torch.no_grad(): 검증 시험지를 풀 때는 가중치를 바꾸면 안 되므로 파이토치 엔진의 미분 및 메모리 추적 회로를 완전히 차단
    with torch.no_grad():
        for X_batch, y_batch in valid_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            out = model(X_batch)                         # 시험지 문장 벡터를 모델에 주입하여 6개 감정 예측 수치 도출
            val_loss += criterion(out, y_batch).item()   # 검증 데이터셋 기준의 모의고사 손실량 누적 합산
            correct += (out.argmax(1) == y_batch).sum().item() # 6개 감정 수치 중 최고점을 찍은 방 번호와 실제 정답이 맞은 개수 합산
            total += len(y_batch)                        # 총 시험을 치른 검증 문장의 개수 누적 계측
            
    avg_val_loss = val_loss / len(valid_loader) # 이 회독 회차의 최종 평균 검증 손실값 계산
    val_acc = correct / total * 100             # 맞춘 정답 개수를 전체 문장 수로 나눈 뒤 백분율 형태의 정확도(%) 점수로 변환

    # 나중에 시각화 그래프 작성을 위해 리스트 보관함에 현재 에포크 성적표 수치 누적 보존
    train_losses.append(avg_train_loss)
    valid_losses.append(avg_val_loss)
    valid_accs.append(val_acc)
    
    # 실시간 콘솔창에 현재 에포크 번호, 훈련 오답량, 모의고사 오답량, 모의고사 정확도 점수를 출력하여 모니터링 구축
    print(f'Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} '
          f'| Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%')
    
    # 코사인 학습률 조정기 작동: 다음 회독으로 넘어가기 전 최적의 미세 조정을 위해 정해진 규칙대로 학습률(LR)을 부드럽게 감소
    scheduler.step()


# ==========================================
# [토막 9] 학습 완료 후 산출물 영구 물리 저장
# ==========================================
# 500회독이 최종 완료된 신경망의 가중치(state_dict)를 지정 경로에 영구 저장합니다.
# 또한 학습 이력이 기록된 리스트들을 넘파이 파일(.npy)로 구워내어 나중에 그래프 분석이 가능하도록 하드디스크에 보관합니다.
torch.save(model.state_dict(), '/root/testAnything/pytorch2/emotion_model.pt')
np.save('train_losses.npy', np.array(train_losses))
np.save('valid_losses.npy', np.array(valid_losses))
np.save('valid_accs.npy', np.array(valid_accs))

print('모델 저장 완료! -> emotion_model.pt / emotion_model_best.pt')