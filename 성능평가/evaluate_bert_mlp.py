# -*- coding: utf-8 -*-
"""
최종본(BERT 임베딩 + Enhanced MLP, 6클래스) 성능 평가 + 시각화 스크립트
=====================================================================
서버(/root/testAnything/pytorch2/)에서 실행:
    pip3 install scikit-learn matplotlib
    python3 evaluate_bert_mlp.py [DATA_DIR] [OUT_DIR]

- 학습 때와 동일한 train_test_split(random_state=42, stratify) 재현으로
  valid셋을 복원해 평가 → 학습 시 valid acc와 직접 비교 가능.
- 주의: 이 valid셋은 early stopping/모델 선택에 사용된 셋이므로
  엄밀한 일반화 성능은 별도 held-out test셋이 필요함 (md 문서 7-2 참고).

산출물:
  metrics_bert.json            지표 전체 (acc, macro/weighted F1, per-class)
  learning_curves_bert.png     train/valid loss + valid acc 곡선
  confusion_matrix_bert.png    혼동행렬 (건수 + 행 정규화)
  per_class_metrics_bert.png   클래스별 P/R/F1 + 클래스 분포
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "/root/testAnything/pytorch2"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else DATA_DIR

# ── 한글 폰트 (없으면 영문 라벨 폴백) ──
KOREAN_LABELS = ['기쁨', '당황', '분노', '불안', '상처', '슬픔']
ENGLISH_LABELS = ['Joy', 'Embarrass', 'Anger', 'Anxiety', 'Hurt', 'Sadness']
kfont = next((f.name for f in font_manager.fontManager.ttflist
              if any(k in f.name for k in ('Nanum', 'AppleGothic', 'Malgun',
                                           'Noto Sans CJK', 'Noto Sans KR'))), None)
if kfont:
    plt.rcParams['font.family'] = kfont
    LABELS = KOREAN_LABELS
else:
    LABELS = ENGLISH_LABELS
plt.rcParams['axes.unicode_minus'] = False
N = len(LABELS)


class EnhancedEmotionMLP(nn.Module):
    """train_mlp.py와 동일한 구조 (변경 금지 — state_dict 키가 일치해야 함)"""
    def __init__(self, input_dim=768, num_classes=6):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(1024, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.model(x)


device = torch.device('mps' if torch.backends.mps.is_available()
                      else 'cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 장치: {device}")

# ── 데이터 로드 및 학습 시 split 재현 ──
X_raw = np.load(os.path.join(DATA_DIR, "train_embeddings.npy")).astype(np.float32)
y_raw = np.load(os.path.join(DATA_DIR, "train_labels.npy")).astype(np.int64)
_, X_valid, _, y_valid = train_test_split(
    X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw)
print(f"valid셋 복원: {X_valid.shape[0]:,}건 × {X_valid.shape[1]}차원")

# ── 모델 로드 (best 우선, 없으면 final) ──
ckpt = os.path.join(DATA_DIR, "emotion_model_best.pt")
if not os.path.exists(ckpt):
    ckpt = os.path.join(DATA_DIR, "emotion_model.pt")
    print("⚠️ emotion_model_best.pt 없음 → emotion_model.pt(마지막 에포크) 사용")
model = EnhancedEmotionMLP().to(device)
model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()
print(f"체크포인트: {ckpt}")

# ── 추론 ──
preds = []
with torch.no_grad():
    for i in range(0, X_valid.shape[0], 2048):
        batch = torch.from_numpy(X_valid[i:i + 2048]).to(device)
        preds.append(model(batch).argmax(1).cpu().numpy())
preds = np.concatenate(preds)

acc = accuracy_score(y_valid, preds)
macro_f1 = f1_score(y_valid, preds, average='macro')
weighted_f1 = f1_score(y_valid, preds, average='weighted')
report = classification_report(y_valid, preds, target_names=LABELS, digits=3)
report_dict = classification_report(y_valid, preds, target_names=LABELS, output_dict=True)
cm = confusion_matrix(y_valid, preds)

print(report)
print(f"Accuracy: {acc*100:.2f}% | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")

with open(os.path.join(OUT_DIR, "metrics_bert.json"), "w", encoding="utf-8") as f:
    json.dump({
        "model": "BERT CLS + EnhancedEmotionMLP (6-class)",
        "checkpoint": os.path.basename(ckpt),
        "eval_set": "valid (8:2 stratified split 재현, random_state=42)",
        "n_eval": int(X_valid.shape[0]),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "labels": KOREAN_LABELS,
        "report": report_dict,
        "confusion_matrix": cm.tolist(),
    }, f, ensure_ascii=False, indent=2)

# ════════ 시각화 ════════

# 1) 학습 곡선 (npy 기록이 있을 때만)
curves = [os.path.join(DATA_DIR, n) for n in
          ("train_losses.npy", "valid_losses.npy", "valid_accs.npy")]
if all(os.path.exists(p) for p in curves):
    tl, vl, va = (np.load(p) for p in curves)
    ep = np.arange(1, len(tl) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(ep, tl, label='Train Loss')
    axes[0].plot(ep, vl, label='Valid Loss')
    best_ep = int(np.argmin(vl)) + 1
    axes[0].axvline(best_ep, color='red', ls='--', alpha=0.6,
                    label=f'best epoch {best_ep}')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Train / Valid Loss'); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(ep, va, color='tab:green')
    axes[1].axhline(va.max(), color='red', ls='--', alpha=0.6,
                    label=f'best {va.max():.2f}%')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Validation Accuracy'); axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle('BERT + Enhanced MLP — Learning Curves', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "learning_curves_bert.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)
else:
    print("⚠️ 학습 기록 npy 없음 → 학습 곡선 생략")

# 2) 혼동 행렬
cm_norm = cm / cm.sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, mat, fmt, title in [
    (axes[0], cm, 'd', 'Confusion Matrix (count)'),
    (axes[1], cm_norm, '.2f', 'Confusion Matrix (row-normalized)'),
]:
    im = ax.imshow(mat, cmap='Blues')
    ax.set_xticks(range(N), LABELS); ax.set_yticks(range(N), LABELS)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(title)
    vmax = mat.max()
    for r in range(N):
        for c in range(N):
            v = mat[r, c]
            ax.text(c, r, format(v, fmt), ha='center', va='center',
                    color='white' if v > vmax * 0.6 else 'black', fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle(f'BERT + Enhanced MLP — Valid Acc {acc*100:.2f}%', fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "confusion_matrix_bert.png"), dpi=150, bbox_inches='tight')
plt.close(fig)

# 3) 클래스별 P/R/F1 + 분포
per = np.array([[report_dict[l][m] for m in ('precision', 'recall', 'f1-score')] for l in LABELS])
support = np.array([report_dict[l]['support'] for l in LABELS])
x = np.arange(N); w = 0.25
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
axes[0].bar(x - w, per[:, 0], w, label='Precision')
axes[0].bar(x, per[:, 1], w, label='Recall')
axes[0].bar(x + w, per[:, 2], w, label='F1')
axes[0].axhline(macro_f1, color='red', ls='--', alpha=0.6, label=f'Macro F1={macro_f1:.3f}')
axes[0].set_xticks(x, LABELS); axes[0].set_ylim(0, 1)
axes[0].set_title('Per-class Precision / Recall / F1 (valid)')
axes[0].legend(fontsize=9); axes[0].grid(axis='y', alpha=0.3)
axes[1].bar(x, support, color='tab:gray')
for i, s in enumerate(support):
    axes[1].text(i, s, f'{int(s):,}', ha='center', va='bottom', fontsize=9)
axes[1].set_xticks(x, LABELS)
axes[1].set_title('Valid Set Class Distribution')
axes[1].grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "per_class_metrics_bert.png"), dpi=150, bbox_inches='tight')
plt.close(fig)

print("저장 완료: metrics_bert.json + PNG 3종 →", OUT_DIR)
