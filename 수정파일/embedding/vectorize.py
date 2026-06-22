import os
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp

from kiwipiepy import Kiwi
from sklearn.feature_extraction.text import TfidfVectorizer


kiwi = Kiwi()

# def tokenize(text):
#     """명사, 형용사, 동사만 추출"""
#     try:
#         tokens = kiwi.tokenize(text)
#         return ' '.join([t.form for t in tokens if t.tag in ('NNG', 'NNP', 'VA', 'VV', 'MAG')])
#     except:
#         return ''

def tokenize(text):
    try:
        tokens = kiwi.tokenize(text)
        result = []

        for t in tokens:
            # 명사, 동사, 형용사, 부사, 감탄사, 어근, 부정 부사
            if t.tag in ('NNG', 'NNP', 'VV', 'VA', 'MAG', 'MAJ', 'IC', 'XR', 'VCN', 'VCP'):
                result.append(t.form)
            # 어미 일부 포함
            elif t.tag.startswith('E'):
                result.append(t.form)
        return ' '.join(result)
    
    except Exception:
        return ''

# CSV 로딩
print("데이터 로딩 중...")
train = pd.read_csv("/root/testAnything/pytorch2/train.csv")
valid = pd.read_csv("/root/testAnything/pytorch2/valid.csv")
test = pd.read_csv("/root/testAnything/pytorch2/test.csv")

# 형태소 분석
print("형태소 분석 중... (시간이 걸릴 수 있어요)")

train['tokenized'] = train['text'].astype(str).apply(tokenize)
print("  학습 완료")

valid['tokenized'] = valid['text'].astype(str).apply(tokenize)
print("  검증 완료")

test['tokenized'] = test['text'].astype(str).apply(tokenize)
print("  테스트 완료")

# print(train.columns)
# print(valid.columns)
# print(test.columns)

# TF-IDF 벡터화
print("\nTF-IDF 벡터화 중...")
# vectorizer = TfidfVectorizer(max_features=10000, min_df=2)
vectorizer = TfidfVectorizer(
    max_features=10000,
    min_df=3,
    max_df=0.9,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train = vectorizer.fit_transform(train['tokenized'])
X_valid = vectorizer.transform(valid['tokenized'])
X_test = vectorizer.transform(test['tokenized'])

# 감정 레이블 → 숫자
# LABEL_MAP = {'기쁨': 0, '슬픔': 1, '분노': 2, '불안': 3, '놀람': 4}

# y_train = train['emotion'].map(LABEL_MAP).values
# y_valid = valid['emotion'].map(LABEL_MAP).values
# y_test = test['emotion'].map(LABEL_MAP).values

y_train = train['label'].astype(np.int64).values
y_valid = valid['label'].astype(np.int64).values
y_test = test['label'].astype(np.int64).values

print("라벨 확인:")
print(train['label'].value_counts())

print("매핑 후 NaN 개수:")
print(pd.isna(y_train).sum())
print(pd.isna(y_valid).sum())
print(pd.isna(y_test).sum())

print("감정 종류:")
print(train['label'].unique())
print(valid['label'].unique())
print(test['label'].unique())

print(train['label'].value_counts(dropna=False))

print(f"\nX_train 크기: {X_train.shape}")
print(f"X_valid 크기: {X_valid.shape}")
print(f"X_test 크기: {X_test.shape}")


# 저장
print("\n저장 중...")
sp.save_npz("/root/testAnything/pytorch2/X_train.npz", X_train)
sp.save_npz("/root/testAnything/pytorch2/X_valid.npz", X_valid)
sp.save_npz("/root/testAnything/pytorch2/X_test.npz", X_test)

np.save("/root/testAnything/pytorch2/y_train.npy", y_train)
np.save("/root/testAnything/pytorch2/y_valid.npy", y_valid)
np.save("/root/testAnything/pytorch2/y_test.npy", y_test)

with open("/root/testAnything/pytorch2/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("모든 파일 저장 완료!")
print("\n저장된 파일:")
print("  X_train.npz, X_valid.npz, X_test.npz (벡터)")
print("  y_train.npy, y_valid.npy, y_test.npy (레이블)")
print("  tfidf_vectorizer.pkl (벡터라이저)")