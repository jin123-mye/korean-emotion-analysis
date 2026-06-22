import torch
import torch.nn as nn
import pickle
from kiwipiepy import Kiwi

# =====================================
# Kiwi 형태소 분석
# =====================================

kiwi = Kiwi()

def tokenize(text):
    try:
        tokens = kiwi.tokenize(text)

        result = []

        for t in tokens:
            if t.tag in (
                'NNG', 'NNP',
                'VV', 'VA',
                'MAG', 'MAJ',
                'IC',
                'XR',
                'VCN', 'VCP'
            ):
                result.append(t.form)

            elif t.tag.startswith('E'):
                result.append(t.form)

        return ' '.join(result)

    except Exception:
        return ''

# =====================================
# 모델 구조
# =====================================

class EmotionMLP(nn.Module):
    def __init__(self, input_dim=10000, num_classes=5):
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

# =====================================
# 클래스 이름
# =====================================

LABELS = [
    "기쁨",
    "슬픔",
    "분노",
    "불안",
    "놀람"
]

# =====================================
# 디바이스
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# =====================================
# TF-IDF 로드
# =====================================

with open("/root/testAnything/pytorch2/tfidf_vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# =====================================
# 모델 로드
# =====================================

model = EmotionMLP(
    input_dim=10000,
    num_classes=5
).to(device)

model.load_state_dict(
    torch.load(
        "/root/testAnything/pytorch2/emotion_model.pt",
        map_location=device
    )
)

model.eval()

print("모델 로딩 완료")

# =====================================
# 추론 루프
# =====================================

while True:

    text = input("\n문장 입력 (종료=q): ").strip()

    if text.lower() == "q":
        break

    tokenized = tokenize(text)

    print("입력:", text)
    print("토큰화:", tokenized)

    x = vectorizer.transform([tokenized])

    x = torch.tensor(
        x.toarray(),
        dtype=torch.float32
    ).to(device)

    with torch.no_grad():

        logits = model(x)

        probs = torch.softmax(
            logits,
            dim=1
        )[0]

        pred = probs.argmax().item()

    print("\n예측 감정 :", LABELS[pred])

    print("\n확률")

    for i, label in enumerate(LABELS):
        print(
            f"{label:4s} : "
            f"{probs[i].item()*100:.2f}%"
        )