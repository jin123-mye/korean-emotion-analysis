import json, os, re
import pandas as pd
from sklearn.model_selection import train_test_split

EMPATHY_MAP = {
    "기쁨": "기쁨", "사랑스러움": "기쁨",
    "슬픔": "슬픔", "상처": "슬픔",
    "화남": "분노", "분노": "분노",
    "두려움": "불안", "불안": "불안",
    "놀라움": "놀람", "당황": "놀람",
    "없음": None, "중립": None,
}

# 문자열을 숫자로 매핑하기 위한 딕셔너리
LABEL_2_ID = {"기쁨": 0, "슬픔": 1, "분노": 2, "불안": 3, "놀람": 4}

def clean_text(text):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    # 💡 물음표(?), 느낌표(!), 한글 자모음(ㅋ, ㅠ)을 보존하여 감정 힌트를 남깁니다.
    text = re.sub(r'[^가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9?! ]', '', text)
    return text

def load_134_dataset(root_dir):
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.json'): continue
            try:
                with open(os.path.join(dirpath, fname), 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except PermissionError: continue

            conversations = data.get('Conversation', [])
            if not conversations: continue

            empathy_texts = {}
            for conv in conversations:
                text = conv.get('Text', '').strip()
                empathy_val = EMPATHY_MAP.get(conv.get('SpeakerEmotionTarget', '').strip())
                
                if text and empathy_val:
                    if empathy_val not in empathy_texts:
                        empathy_texts[empathy_val] = []
                    empathy_texts[empathy_val].append(clean_text(text))

            for empathy_val, texts in empathy_texts.items():
                combined = ' '.join(texts)
                if len(combined) >= 10:
                    records.append({'text': combined, 'label': LABEL_2_ID[empathy_val]})
    return records

def load_046_dataset(root_dir):
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.json'): continue
            try:
                with open(os.path.join(dirpath, fname), 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except PermissionError: continue

            empathy_val = EMPATHY_MAP.get(data.get('info', {}).get('speaker_emotion', '').strip())
            if not empathy_val: continue

            texts = []
            for utt in data.get('utterances', []):
                if utt.get('role') == 'speaker' and utt.get('text', '').strip():
                    texts.append(clean_text(utt['text']))

            combined = ' '.join(texts)
            if len(combined) >= 10:
                records.append({'text': combined, 'label': LABEL_2_ID[empathy_val]})
    return records

# 데이터 로딩 및 병합
print("데이터 로딩 중...")
df = pd.DataFrame(load_134_dataset("01-1.정식개방데이터/Training/02.라벨링데이터") + 
                  load_046_dataset("046.공감형 대화/01-1.정식개방데이터/Training/02.라벨링데이터"))

if len(df) == 0:
    print("[경고] 데이터가 없습니다. 경로를 확인하세요.")
else:
    print(f"전체 데이터 개수: {len(df)}개")
    
    # 데이터셋 분할 (Stratify 유지하여 비율 균형 맞춤)
    train, temp = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    valid, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp['label'])

    # CSV 저장
    train.to_csv("train.csv", index=False, encoding='utf-8-sig')
    valid.to_csv("valid.csv", index=False, encoding='utf-8-sig')
    test.to_csv("test.csv", index=False, encoding='utf-8-sig')
    print("train.csv, valid.csv, test.csv 저장 완료!")