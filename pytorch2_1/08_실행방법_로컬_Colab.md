# 실행 방법 — 로컬 & Colab

> 두 가지를 각각 로컬/Colab에서 돌리는 법.
> **(1) 현재 파이프라인** = kiwi → TF-IDF → MLP (≈48%)
> **(2) 개선안** = KcELECTRA 파인튜닝 (80% 목표, 코드는 `06_성능개선_핸드오프.md` 참고)

---

# A. 로컬 (이 Mac)

데이터(`01-1.정식개방데이터/`, `046.공감형 대화/`)와 스크립트가 이미 폴더에 있음. 환경도 구성 완료.

## A-1. 현재 파이프라인 (TF-IDF + MLP)

```bash
cd "/Users/jeongjinmyeong/Desktop/딥러닝프로그램 팀플"

python3 preprocess.py      # 데이터 → train/valid/test.csv  (재생성할 때만)
python3 vectorize.py       # 형태소 + TF-IDF → X_*.npz, y_*.npy
python3 train_model.py     # MLP 학습 → emotion_model_best.pt
python3 evaluate.py        # 평가 → confusion_matrix.png, loss_curve.png
```

- **장치**: 코드가 자동으로 `mps`(애플 GPU) 사용. 별도 설정 불필요.
- **소요**: preprocess ~1분, vectorize 수 분, train 수 분(조기종료), evaluate 1분.
- **패키지**(이미 설치됨): `pandas scikit-learn scipy numpy kiwipiepy torch matplotlib seaborn`
  - 새 환경이면: `pip3 install pandas scikit-learn scipy numpy kiwipiepy torch matplotlib seaborn`

## A-2. 개선안 (KcELECTRA) — 로컬

```bash
pip3 install transformers datasets accelerate
# finetune.py 는 06 문서의 코드를 그대로 사용 (경로 그대로, BASE 불필요)
python3 finetune.py
```

- 로컬도 `mps`로 돌아가지만 **Transformer 학습은 느림**. 처음엔 데이터를 클래스당 1만 개로 줄여서 동작 확인 후 늘릴 것.
- **속도가 답답하면 Colab(B-2)을 쓰는 걸 권장.**

---

# B. Colab

데이터를 **Google Drive에 업로드**해두고 거기서 돌린다. 모든 경로는 맨 위 `BASE` 변수만 맞추면 됨.

### 드라이브 폴더 구조 (이렇게 올릴 것)
```
MyDrive/emotion_project/
├── 01-1.정식개방데이터/Training/02.라벨링데이터/...
├── 046.공감형 대화/01-1.정식개방데이터/Training/02.라벨링데이터/...
└── (결과 파일이 여기 저장됨)
```

### 공통 — 셀 1: GPU 확인 + 드라이브 연결
```python
import torch
print("장치:", "GPU ✅" if torch.cuda.is_available() else "CPU ❌ → 런타임>런타임 유형 변경>T4 GPU")
from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/emotion_project'
```

## B-1. 현재 파이프라인 (TF-IDF + MLP) — Colab

- 전체 셀(전처리/벡터화/학습/평가)은 **`07_Colab_전처리_학습_전체가이드.md`** 에 정리돼 있음. 그대로 사용.
- 단, 07 문서 대비 이번에 바뀐 2가지를 반영할 것:
  1. **전처리**: 중간 길이 청킹 사용 → 로컬 `preprocess.py`의 `load_134/046` 함수와 `TARGET_LEN=80, MIN_LEN=20` 로직으로 교체 (07의 함수를 최신본으로 덮어쓰기).
  2. **벡터화 POS**: 감탄사 추가 →
     ```python
     if t.tag in ('NNG','NNP','VA','VV','MAG','IC')
     ```
- 셀 실행 순서: 셀1(연결) → 전처리 → 벡터화 → 학습 → 평가. **위에서 아래로 순서대로.**

## B-2. 개선안 (KcELECTRA) — Colab ★권장

```python
# 셀 2
!pip -q install transformers datasets accelerate
```

```python
# 셀 3 — 06 문서의 finetune.py 코드를 붙이되, csv 경로만 BASE로 변경
train_dl = DataLoader(DS(f"{BASE}/train.csv"), batch_size=32, shuffle=True, collate_fn=collate)
valid_dl = DataLoader(DS(f"{BASE}/valid.csv"), batch_size=64, collate_fn=collate)
# ... 학습 후
model.save_pretrained(f"{BASE}/kcelectra_emotion")
tok.save_pretrained(f"{BASE}/kcelectra_emotion")
```

- **반드시 T4 GPU 런타임**(셀 1에서 `GPU ✅` 확인). CPU면 매우 느림.
- `train.csv`/`valid.csv`/`test.csv`만 드라이브에 있으면 됨 (원본 json·TF-IDF 불필요).
  → 로컬에서 만든 csv를 드라이브에 올려서 바로 학습 가능.
- 기대 정확도 80%대. 에포크 3이면 충분.

---

# C. 환경 비교 요약

| 항목 | 로컬(Mac) | Colab |
|------|-----------|-------|
| 데이터 위치 | 폴더에 이미 있음 | 드라이브 업로드 필요 |
| 경로 | 상대경로 그대로 | `BASE` 변수로 지정 |
| 장치 | `mps` (자동) | T4 GPU (런타임 설정) |
| TF-IDF+MLP | 빠름, 바로 가능 | 07 가이드 사용 |
| KcELECTRA | 느림(동작 확인용) | **빠름, 권장** |
| 세션 | 안 끊김 | 끊기면 셀1부터 재실행(드라이브 데이터는 유지) |

---

# D. 자주 나는 문제

- **134 데이터 0건**: 경로/업로드 문제. `os.walk` 결과 json 개수부터 출력해 확인 (로컬은 11,023개 정상).
- **컬럼 KeyError('emotion')**: csv 컬럼명이 `emotion`인지 확인. 다른 이름(EMPATHY 등)이면 통일.
- **메모리 터짐(OOM)**: TF-IDF를 전체 `.toarray()` 하지 말 것. `train_model.py`의 `SparseDataset`처럼 배치 단위로만 dense 변환.
- **그림 한글 깨짐**: 로컬은 `plt.rcParams['font.family']='AppleGothic'`, Colab은 나눔폰트 설치
  ```python
  !apt -qq install fonts-nanum
  import matplotlib.font_manager as fm
  fm.fontManager.addfont('/usr/share/fonts/truetype/nanum/NanumGothic.ttf')
  plt.rcParams['font.family']='NanumGothic'
  ```
- **Colab 세션 종료**: 학습 끝나면 결과를 꼭 `BASE`(드라이브)에 저장. `/content`에 저장하면 세션 끊길 때 사라짐.
