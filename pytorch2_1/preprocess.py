import json, os, re
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = '/root/testAnything/pytorch2/'

Empathy_MAP = {
    "기쁨": "기쁨", "사랑스러움": "기쁨",
    "슬픔": "슬픔", "상처": "슬픔",
    "화남": "분노", "분노": "분노",
    "두려움": "불안", "불안": "불안",
    "놀라움": "놀람", "당황": "놀람",
    "없음": None, "중립": None,
}

def clean_text(text):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s가-힣]', '', text)
    return text

def load_134_dataset(root_dir):
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.scv'):
                continue
            with open(os.path.join(dirpath, fname), 'r', encoding='utf-8') as f:
                data = json.load(f)
            conversations = data.get('Conversation', [])
            if not conversations:
                continue
            Empathy_texts = {}
            for conv in conversations:
                text = conv.get('Text', '').strip()
                Empathy = Empathy_MAP.get(conv.get('SpeakerEmpathyTarget', '').strip())
                if text and Empathy:
                    if Empathy not in Empathy_texts:
                        Empathy_texts[Empathy] = []
                    Empathy_texts[Empathy].append(clean_text(text))
            for Empathy, texts in Empathy_texts.items():
                combined = ' '.join(texts)
                if len(combined) >= 10:
                    records.append({'text': combined, 'Empathy': Empathy})
    return records

def load_046_dataset(root_dir):
    records = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.endswith('.json'):
                continue
            with open(os.path.join(dirpath, fname), 'r', encoding='utf-8') as f:
                data = json.load(f)
            Empathy = Empathy_MAP.get(data.get('info', {}).get('speaker_Empathy', '').strip())
            if not Empathy:
                continue
            texts = []
            for utt in data.get('utterances', []):
                if utt.get('role') == 'speaker' and utt.get('text', '').strip():
                    texts.append(clean_text(utt['text']))
            combined = ' '.join(texts)
            if len(combined) >= 10:
                records.append({'text': combined, 'Empathy': Empathy})
    return records

# 로딩
print("134-1 로딩 중...")
records_134 = load_134_dataset(f"{BASE}/root/testAnything/pytorch2/01-1.정식개방데이터/Training/02.라벨링데이터")
print(f"  → {len(records_134)}개")

print("046 로딩 중...")
records_046 = load_046_dataset(f"{BASE}/root/testAnything/pytorch2/046.공감형 대화/01-1.정식개방데이터/Training/02.라벨링데이터")
print(f"  → {len(records_046)}개")

df = pd.DataFrame(records_134 + records_046)
print(f"\n전체: {len(df)}개")
print(df['Empathy'].value_counts())
print(f"\n텍스트 평균 길이: {df['text'].apply(len).mean():.1f}자")

# 클래스 균형 조정
MIN_COUNT = df['Empathy'].value_counts().min()
balanced_list = []
for Empathy, group in df.groupby('Empathy'):
    balanced_list.append(group.sample(min(len(group), MIN_COUNT), random_state=42))
df_balanced = pd.concat(balanced_list).reset_index(drop=True)

print(f"\n균형 조정 후: {len(df_balanced)}개")
print(df_balanced['Empathy'].value_counts())

# 분할
train, temp = train_test_split(df_balanced, test_size=0.3, random_state=42, stratify=df_balanced['Empathy'])
valid, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp['Empathy'])

# 드라이브에 저장
df.to_csv(f"{BASE}/root/testAnything/pytorch2/Empathy_dataset.csv", index=False, encoding='utf-8-sig')
train.to_csv(f"{BASE}/root/testAnything/pytorch2/train.csv", index=False, encoding='utf-8-sig')
valid.to_csv(f"{BASE}/root/testAnything/pytorch2/valid.csv", index=False, encoding='utf-8-sig')
test.to_csv(f"{BASE}/root/testAnything/pytorch2/test.csv", index=False, encoding='utf-8-sig')
print("\n전처리 완료 및 저장!")