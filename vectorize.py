import pandas as pd
import pickle
from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp

kiwi = Kiwi()

def tokenize(text):
    """명사, 형용사, 동사, 부사, 감탄사(IC) 추출 — 감탄사는 감정 신호가 큼"""
    try:
        tokens = kiwi.tokenize(text)
        return ' '.join([t.form for t in tokens
                         if t.tag in ('NNG', 'NNP', 'VA', 'VV', 'MAG', 'IC')])
    except:
        return ''

# CSV 로딩
print("데이터 로딩 중...")
train = pd.read_csv("train.csv")
valid = pd.read_csv("valid.csv")
test = pd.read_csv("test.csv")

# 형태소 분석
print("형태소 분석 중... (시간이 걸릴 수 있어요)")
train['tokenized'] = train['text'].astype(str).apply(tokenize)
print("  학습 완료")
valid['tokenized'] = valid['text'].astype(str).apply(tokenize)
print("  검증 완료")
test['tokenized'] = test['text'].astype(str).apply(tokenize)
print("  테스트 완료")

# TF-IDF 벡터화
print("\nTF-IDF 벡터화 중...")
vectorizer = TfidfVectorizer(max_features=10000, min_df=2)
X_train = vectorizer.fit_transform(train['tokenized'])
X_valid = vectorizer.transform(valid['tokenized'])
X_test = vectorizer.transform(test['tokenized'])

# 감정 레이블 → 숫자
LABEL_MAP = {'기쁨': 0, '슬픔': 1, '분노': 2, '불안': 3, '놀람': 4}
y_train = train['emotion'].map(LABEL_MAP).values
y_valid = valid['emotion'].map(LABEL_MAP).values
y_test = test['emotion'].map(LABEL_MAP).values

print(f"\nX_train 크기: {X_train.shape}")
print(f"X_valid 크기: {X_valid.shape}")
print(f"X_test 크기: {X_test.shape}")

# 저장
print("\n저장 중...")
sp.save_npz("X_train.npz", X_train)
sp.save_npz("X_valid.npz", X_valid)
sp.save_npz("X_test.npz", X_test)

import numpy as np
np.save("y_train.npy", y_train)
np.save("y_valid.npy", y_valid)
np.save("y_test.npy", y_test)

with open("tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("모든 파일 저장 완료!")
print("\n저장된 파일:")
print("  X_train.npz, X_valid.npz, X_test.npz (벡터)")
print("  y_train.npy, y_valid.npy, y_test.npy (레이블)")
print("  tfidf_vectorizer.pkl (벡터라이저)")