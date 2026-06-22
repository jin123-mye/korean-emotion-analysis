# 한국어 감정 분석 엔진 — 감정 분석 기반 맞춤형 음악 추천 시스템

> 학교 딥러닝 프로그래밍 수업의 **3인 팀 프로젝트**입니다.
> 3조: 정진명(PM, 데이터·보고서) · 양은총(Engineer, 모델 학습) · 윤동호(Analyst, 성능 평가·시각화)
> (팀원 전원 동의 하에 코드/문서를 공개합니다.)

## 프로젝트 소개

한국어 문장을 입력받아 감정을 분류하는 딥러닝 엔진입니다. 최종 목표는 사용자의
감정에 맞춰 음악을 추천하는 서비스의 분류 모듈로 쓰는 것이었습니다.

프로젝트는 두 단계로 진행되었습니다.

1. **1차(레거시)**: 형태소 분석(Kiwi) + TF-IDF 벡터화 + MLP, 5클래스
   (기쁨/슬픔/분노/불안/놀람 — 당황→놀람, 상처→슬픔으로 병합)
2. **2차(최종)**: 사전학습 BERT 문맥 임베딩 + Enhanced MLP, 6클래스
   (기쁨/당황/분노/불안/상처/슬픔 — 원본 라벨 그대로 사용)

TF-IDF는 단어 빈도만 반영해 어순·문맥·부정 표현을 담지 못하는 한계가 있어,
이를 BERT 임베딩으로 개선한 것이 2차 버전입니다.

## 데이터셋 (저장소에는 미포함)

AI Hub의 한국어 대화 데이터셋 2종을 사용했습니다.

- AI Hub 정식 개방 데이터 ("01-1.정식개방데이터" — 실내 대화 라벨링 데이터)
- AI Hub "046.공감형 대화" 데이터셋

> 라이선스 및 용량(수 GB) 문제로 원본 라벨링 데이터는 이 저장소에 포함하지
> 않았습니다. AI Hub에서 별도로 다운로드해 같은 경로에 두면 코드가 그대로 동작합니다.
> (재배포 가능 여부는 AI Hub 이용약관 확인이 필요합니다 — **확인 필요**.)
> 같은 이유로, 데이터로부터 미리 뽑아둔 대형 임베딩 캐시 파일(수백 MB대 `.npy`/`.npz`/`.pt`)도
> 제외했습니다 — 모두 코드 재실행으로 재생성 가능합니다.

## 기술 스택

- Python, PyTorch
- kiwipiepy (한국어 형태소 분석, 1차)
- HuggingFace `transformers` — BERT 계열 사전학습 모델 (2차)
- scikit-learn (TF-IDF, train/test split, 평가 지표)
- pandas / numpy / scipy.sparse / matplotlib / seaborn

## 폴더 구조

```
check_data.py / preprocess.py / vectorize.py / train_model.py / evaluate.py
                    1차(레거시) TF-IDF + MLP 파이프라인 (5클래스)

pytorch2_1/         2차 BERT 임베딩 실험 코드 모음 (여러 버전 시도 포함)
성능평가/            BERT + Enhanced MLP 최종 성능 평가/시각화 스크립트
수정파일/            학습 스크립트 수정본

*.pdf, *.pptx        팀 보고서 · 발표자료 · 인수인계 문서
md 파일/             발표 대본, 예상 질문 등 보조 문서
```

## 파이프라인 (1차, 레거시)

```
check_data.py      원본 JSON 라벨 구조 확인용 (선택)
        ↓
preprocess.py       2개 데이터셋 로딩 → 라벨 5클래스 통일 → 청크 분할 → 클래스 균형 조정
        ↓
vectorize.py         Kiwi 형태소 분석 → TF-IDF(10,000차원) 벡터화
        ↓
train_model.py        EmotionMLP(10000→256→128→64→5) 학습
                     Adam + ReduceLROnPlateau + EarlyStopping(patience=10)
        ↓
evaluate.py           테스트셋 평가 → classification_report, confusion_matrix.png 등
```

## 파이프라인 (2차, BERT 최종본)

`pytorch2_1/`에서 BERT CLS 임베딩(768차원)을 추출하고, `성능평가/evaluate_bert_mlp.py`에서
`EnhancedEmotionMLP`(768→1024→256→64→6, LayerNorm+GELU)를 평가합니다.
8:2 층화 분할(stratify, random_state=42)을 학습 때와 동일하게 재현해 검증셋을 평가합니다.

## 성능

**1차(레거시) TF-IDF+MLP, 테스트셋 23,134건 (`성능평가/metrics_legacy.json` 실측값)**

| 지표 | 값 |
|---|---|
| Accuracy | 48.00% |
| Macro F1 | 0.4805 |
| Weighted F1 | 0.4805 |

클래스별 성능(F1): 기쁨 0.469 / 슬픔 0.531 / 분노 0.483 / 불안 0.533 / 놀람 0.386

> **2차(BERT) 모델의 정량 평가 수치는 이 저장소 기준 확인되지 않았습니다 (`metrics_bert.json`
> 파일 없음).** 보고서(PDF)에 기재된 목표치는 정확도 80% 이상, Macro F1 0.75 이상이었으나,
> 이는 목표값이며 실측값이 아닙니다. 직접 `성능평가/evaluate_bert_mlp.py`를 재현해
> 실측한 뒤 채워 넣는 것을 권장합니다 — **확인 필요**.

## 실행 방법

```bash
pip install torch scikit-learn kiwipiepy transformers pandas numpy scipy matplotlib seaborn

# 1. AI Hub 데이터셋을 01-1.정식개방데이터/, 046.공감형 대화/ 경로에 준비

# 1차(레거시) 파이프라인
python preprocess.py
python vectorize.py
python train_model.py
python evaluate.py

# 2차(BERT) 평가 (임베딩 추출은 pytorch2_1/ 스크립트로 별도 수행)
python 성능평가/evaluate_bert_mlp.py
```

## 트러블슈팅 / 배운 점

- 형태소 분석 후 TF-IDF로 변환한 sparse 행렬을 한 번에 dense로 바꾸면 메모리가
  부족해서, `SparseDataset`에서 배치 단위로만 `.toarray()` 하도록 처리했습니다.
- 원본 라벨이 6개(기쁨/당황/분노/불안/상처/슬픔)였는데, 1차 버전에서는 표본이 적은
  클래스(당황/상처)를 병합해 5개로 줄여 학습 안정성을 높였습니다.
- 1차 TF-IDF 모델은 정확도 48%로, 어순·문맥·부정 표현을 반영하지 못하는 한계가
  뚜렷했습니다. 이를 보완하기 위해 BERT 문맥 임베딩 기반 2차 모델로 전환했습니다.

## 한계 및 개선 방향

- 1차 모델 정확도(48%)는 실용 수준에는 못 미칩니다.
- 2차(BERT) 모델의 정량 평가가 이 저장소에는 남아있지 않아, 실제 개선 폭은
  재현 실험으로 확인이 필요합니다.
- 데이터셋 라이선스 재배포 가능 여부 확인이 필요합니다.

## 역할 (정진명)

데이터 수집/전처리, 1차(레거시) TF-IDF+MLP 파이프라인 전체 구현, 보고서 작성을
담당했습니다. 2차 BERT 모델 학습은 양은총, 성능 평가/시각화는 윤동호가 담당했습니다.
