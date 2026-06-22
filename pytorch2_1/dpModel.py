import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer, 
    EarlyStoppingCallback
)
from sklearn.metrics import classification_report, accuracy_score

# 1. 데이터셋 로드 및 토크나이저 준비
print("데이터셋 및 토크나이저 로드 중...")
dataset = load_dataset('csv', data_files={'train': 'train.csv', 'validation': 'valid.csv', 'test': 'test.csv'})

# 한국어 구어체/댓글 계열에 가장 우수한 성능을 내는 Beomi님의 KcBERT 사용
MODEL_NAME = "beomi/kcbert-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_function(examples):
    return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# 2. 평가 지표 정의
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

# 3. 모델 정의 (5개 감정 클래스 분류용)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"사용 장치: {device}")

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=5)

# 4. 학습 파라미터 (학습률 조정 및 스케줄러 핵심 설정)
training_args = TrainingArguments(
    output_dir="./bert_results",
    num_train_epochs=5,                 # BERT 계열은 3~5 에폭이면 충분히 수렴합니다.
    per_device_train_batch_size=32,      # GPU 메모리가 부족하면 16으로 낮추세요.
    per_device_eval_batch_size=32,
    
    # 💡 [핵심: 학습률 설정] BERT Fine-tuning 국룰 학습률 및 스케줄러 적용
    learning_rate=3e-5,                 # 초기 학습률 0.00003
    weight_decay=0.01,                  # 가중치 규제 적용
    warmup_ratio=0.1,                   # 초반 10% 구간은 학습률을 서서히 올림 (안정성 확보)
    lr_scheduler_type="linear",         # 선형 감소 스케줄러 자동으로 결합됨
    
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,        # 가장 안정한 최적의 모델 저장
    metric_for_best_model="accuracy",
    report_to="none"
)

# 5. 트레이너 선언 및 학습 시작 (Early Stopping 추가)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['validation'],
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)] # 2에폭 동안 Acc 안 오르면 종료
)

print("BERT 미세조정(Fine-tuning) 시작...")
trainer.train()

# 6. 최종 테스트 데이터셋 평가 및 리포트 출력
print("\n=== 최종 테스트 데이터셋 평가 ===")
predictions = trainer.predict(tokenized_datasets['test'])
preds = np.argmax(predictions.predictions, axis=1)
labels = predictions.label_ids

LABELS = ["Joy", "Sadness", "Anger", "Anxiety", "Surprise"]
print(classification_report(labels, preds, target_names=LABELS))