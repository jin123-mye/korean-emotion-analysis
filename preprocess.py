import json
import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

# 감정 레이블 통일 매핑
EMOTION_MAP = {
    "기쁨": "기쁨", "사랑스러움": "기쁨",
    "슬픔": "슬픔", "상처": "슬픔",
    "화남": "분노", "분노": "분노",
    "두려움": "불안", "불안": "불안",
    "놀라움": "놀람", "당황": "놀람",
    "없음": None, "중립": None,
}

# 청킹 파라미터: 발화 단위(너무 짧음)도, 대화 전체(너무 김)도 아닌 중간 길이
TARGET_LEN = 80   # 이 길이를 넘으면 하나의 청크로 끊음
MIN_LEN = 20      # 이보다 짧은 청크는 버림


def clean_text(text):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s가-힣]', '', text)
    return text


def chunk_emit(records, emotion, buf):
    """버퍼에 모인 발화들을 하나의 청크로 만들어 records에 추가"""
    combined = ' '.join(buf).strip()
    if len(combined) >= MIN_LEN:
        records.append({'text': combined, 'emotion': emotion})


def load_134_dataset(root_dir):
    """발화를 감정별로 순서대로 모아 TARGET_LEN 단위 청크로 분할"""
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.json'):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception as e:
                print(f"오류 {fpath}: {e}")
                continue

            # 감정별 진행 중인 버퍼 (텍스트 리스트, 현재 길이)
            buffers = {}
            lengths = {}
            for conv in data.get('Conversation', []):
                text = clean_text(conv.get('Text', '').strip())
                emotion = EMOTION_MAP.get(conv.get('SpeakerEmotionTarget', '').strip())
                if not (text and emotion):
                    continue
                buffers.setdefault(emotion, [])
                lengths.setdefault(emotion, 0)
                buffers[emotion].append(text)
                lengths[emotion] += len(text)
                # 목표 길이 도달 시 청크 확정
                if lengths[emotion] >= TARGET_LEN:
                    chunk_emit(records, emotion, buffers[emotion])
                    buffers[emotion] = []
                    lengths[emotion] = 0
            # 남은 버퍼 처리
            for emotion, buf in buffers.items():
                if buf:
                    chunk_emit(records, emotion, buf)
    return records


def load_046_dataset(root_dir):
    """speaker 발화를 순서대로 모아 TARGET_LEN 단위 청크로 분할"""
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.json'):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except Exception as e:
                print(f"오류 {fpath}: {e}")
                continue

            emotion = EMOTION_MAP.get(data.get('info', {}).get('speaker_emotion', '').strip())
            if not emotion:
                continue

            buf, length = [], 0
            for utt in data.get('utterances', []):
                if utt.get('role') != 'speaker':
                    continue
                text = clean_text(utt.get('text', '').strip())
                if not text:
                    continue
                buf.append(text)
                length += len(text)
                if length >= TARGET_LEN:
                    chunk_emit(records, emotion, buf)
                    buf, length = [], 0
            if buf:
                chunk_emit(records, emotion, buf)
    return records


# 데이터 로딩
print("134-1 데이터셋 로딩 중...")
records_134 = load_134_dataset("01-1.정식개방데이터/Training/02.라벨링데이터")
print(f"  → {len(records_134)}개")

print("046 데이터셋 로딩 중...")
records_046 = load_046_dataset("046.공감형 대화/01-1.정식개방데이터/Training/02.라벨링데이터")
print(f"  → {len(records_046)}개")

df = pd.DataFrame(records_134 + records_046)
print(f"\n전체: {len(df)}개")
print(df['emotion'].value_counts())
print(f"\n텍스트 평균 길이: {df['text'].apply(len).mean():.1f}자")
print(f"텍스트 중앙값 길이: {df['text'].apply(len).median():.0f}자")

# 클래스 균형 조정 (최소 클래스 기준, 단 상한 MAX_PER_CLASS)
MAX_PER_CLASS = 60000
target = min(df['emotion'].value_counts().min(), MAX_PER_CLASS)
print(f"\n클래스당 {target}개로 균형 조정")
balanced_list = []
for emotion, group in df.groupby('emotion'):
    balanced_list.append(group.sample(min(len(group), target), random_state=42))
df_balanced = pd.concat(balanced_list).reset_index(drop=True)
print(f"균형 조정 후: {len(df_balanced)}개")
print(df_balanced['emotion'].value_counts())

# 분할 70/15/15
train, temp = train_test_split(df_balanced, test_size=0.3, random_state=42,
                               stratify=df_balanced['emotion'])
valid, test = train_test_split(temp, test_size=0.5, random_state=42,
                               stratify=temp['emotion'])
print(f"\n학습 {len(train)} / 검증 {len(valid)} / 테스트 {len(test)}")

# 저장 (emotion_dataset.csv는 균형 조정 전 전체)
df.to_csv("emotion_dataset.csv", index=False, encoding='utf-8-sig')
train.to_csv("train.csv", index=False, encoding='utf-8-sig')
valid.to_csv("valid.csv", index=False, encoding='utf-8-sig')
test.to_csv("test.csv", index=False, encoding='utf-8-sig')
print("\n저장 완료!")
