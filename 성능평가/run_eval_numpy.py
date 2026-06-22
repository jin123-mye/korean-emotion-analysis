# -*- coding: utf-8 -*-
"""torch 없이 .pt state_dict를 직접 파싱해 NumPy로 MLP 추론 + 평가 + 시각화.
eval 모드에서 Dropout=항등, 나머지는 Linear+ReLU뿐이므로 torch 결과와 동일."""
import io
import json
import pickle
import sys
import zipfile
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, accuracy_score)
import koreanize_matplotlib  # noqa: F401  (NanumGothic 등록)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = sys.argv[1]
OUT_DIR = sys.argv[2]

DTYPE_MAP = {
    'FloatStorage': np.float32, 'DoubleStorage': np.float64,
    'LongStorage': np.int64, 'IntStorage': np.int32, 'HalfStorage': np.float16,
}


def load_state_dict_numpy(pt_path):
    """torch.save(state_dict)로 저장된 zip 포맷 .pt를 numpy dict로 로드"""
    zf = zipfile.ZipFile(pt_path)
    pkl_name = next(n for n in zf.namelist() if n.endswith('/data.pkl'))
    prefix = pkl_name.rsplit('/', 1)[0]

    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch._utils' and name == '_rebuild_tensor_v2':
                def rebuild(storage, offset, size, stride, *_):
                    buf, dt = storage
                    a = np.frombuffer(buf, dtype=dt)
                    if size == ():
                        return a[offset].copy()
                    from numpy.lib.stride_tricks import as_strided
                    strides = tuple(s * a.itemsize for s in stride)
                    return as_strided(a[offset:], shape=tuple(size),
                                      strides=strides).copy()
                return rebuild
            if module == 'collections' and name == 'OrderedDict':
                return OrderedDict
            if module == 'torch' and name.endswith('Storage'):
                return name  # 문자열 마커로 충분
            raise pickle.UnpicklingError(f'unexpected: {module}.{name}')

        def persistent_load(self, pid):
            _, storage_type, key, _, _ = pid
            return (zf.read(f'{prefix}/data/{key}'), DTYPE_MAP[storage_type])

    return U(io.BytesIO(zf.read(pkl_name))).load()


sd = load_state_dict_numpy(f"{DATA_DIR}/emotion_model_best.pt")
print("state_dict 로드:")
for k, v in sd.items():
    print(f"  {k}: {tuple(v.shape)}")

W = [sd[f'model.{i}.weight'] for i in (0, 3, 6, 9)]
B = [sd[f'model.{i}.bias'] for i in (0, 3, 6, 9)]


def forward(X):
    h = X @ W[0].T + B[0]; np.maximum(h, 0, out=h)
    h = h @ W[1].T + B[1]; np.maximum(h, 0, out=h)
    h = h @ W[2].T + B[2]; np.maximum(h, 0, out=h)
    return h @ W[3].T + B[3]


X_test = sp.load_npz(f"{DATA_DIR}/X_test.npz").tocsr()
y_test = np.load(f"{DATA_DIR}/y_test.npy")
print(f"\ntest셋: {X_test.shape[0]:,}건 × {X_test.shape[1]}차원")

preds = []
for i in range(0, X_test.shape[0], 4096):
    logits = forward(X_test[i:i + 4096].toarray().astype(np.float32))
    preds.append(logits.argmax(1))
preds = np.concatenate(preds)

LABELS = ['기쁨', '슬픔', '분노', '불안', '놀람']
Ncls = 5
acc = accuracy_score(y_test, preds)
macro_f1 = f1_score(y_test, preds, average='macro')
weighted_f1 = f1_score(y_test, preds, average='weighted')
report = classification_report(y_test, preds, target_names=LABELS, digits=3)
report_dict = classification_report(y_test, preds, target_names=LABELS, output_dict=True)
cm = confusion_matrix(y_test, preds)

print(report)
print(f"Accuracy: {acc*100:.2f}% | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")

with open(f"{OUT_DIR}/metrics_legacy.json", "w", encoding="utf-8") as f:
    json.dump({
        "model": "legacy TF-IDF MLP (5-class)",
        "eval_set": "held-out test (23,134건)",
        "accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1,
        "labels": LABELS, "report": report_dict,
        "confusion_matrix": cm.tolist(),
    }, f, ensure_ascii=False, indent=2)

# ── 1) 학습 곡선 ──
tl = np.load(f"{DATA_DIR}/train_losses.npy")
vl = np.load(f"{DATA_DIR}/valid_losses.npy")
va = np.load(f"{DATA_DIR}/valid_accs.npy")
ep = np.arange(1, len(tl) + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(ep, tl, 'o-', label='Train Loss')
axes[0].plot(ep, vl, 's-', label='Valid Loss')
best_ep = int(np.argmin(vl)) + 1
axes[0].axvline(best_ep, color='red', ls='--', alpha=0.6, label=f'best epoch {best_ep}')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
axes[0].set_title('Train / Valid Loss — 과적합 패턴 확인')
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(ep, va, 'd-', color='tab:green', label='Valid Acc')
axes[1].axhline(va.max(), color='red', ls='--', alpha=0.5, label=f'best {va.max():.2f}%')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Validation Accuracy'); axes[1].legend(); axes[1].grid(alpha=0.3)
fig.suptitle('구버전 TF-IDF MLP — 학습 곡선', fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/learning_curves_legacy.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# ── 2) 혼동 행렬 ──
cm_norm = cm / cm.sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, mat, fmt, title in [(axes[0], cm, 'd', 'Confusion Matrix (건수)'),
                            (axes[1], cm_norm, '.2f', 'Confusion Matrix (행 정규화 = recall)')]:
    im = ax.imshow(mat, cmap='Blues')
    ax.set_xticks(range(Ncls), LABELS); ax.set_yticks(range(Ncls), LABELS)
    ax.set_xlabel('예측'); ax.set_ylabel('정답'); ax.set_title(title)
    vmax = mat.max()
    for r in range(Ncls):
        for c in range(Ncls):
            v = mat[r, c]
            ax.text(c, r, format(v, fmt), ha='center', va='center',
                    color='white' if v > vmax * 0.6 else 'black', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle(f'구버전 모델 — Test Accuracy {acc*100:.2f}%', fontsize=13)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/confusion_matrix_legacy.png", dpi=150, bbox_inches='tight')
plt.close(fig)

# ── 3) 클래스별 지표 + 분포 ──
per = np.array([[report_dict[l][m] for m in ('precision', 'recall', 'f1-score')] for l in LABELS])
support = np.array([report_dict[l]['support'] for l in LABELS])
x = np.arange(Ncls); w = 0.25
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].bar(x - w, per[:, 0], w, label='Precision')
axes[0].bar(x, per[:, 1], w, label='Recall')
axes[0].bar(x + w, per[:, 2], w, label='F1')
axes[0].axhline(macro_f1, color='red', ls='--', alpha=0.6, label=f'Macro F1={macro_f1:.3f}')
axes[0].set_xticks(x, LABELS); axes[0].set_ylim(0, 1)
axes[0].set_title('클래스별 Precision / Recall / F1 (test)')
axes[0].legend(fontsize=9); axes[0].grid(axis='y', alpha=0.3)
axes[1].bar(x, support, color='tab:gray')
for i, s in enumerate(support):
    axes[1].text(i, s, f'{int(s):,}', ha='center', va='bottom', fontsize=9)
axes[1].set_xticks(x, LABELS)
axes[1].set_title('Test셋 클래스 분포')
axes[1].grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/per_class_metrics_legacy.png", dpi=150, bbox_inches='tight')
plt.close(fig)

print("\n저장 완료 →", OUT_DIR)
