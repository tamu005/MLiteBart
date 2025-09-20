import os
import torch
import evaluate
from datasets import load_dataset
from transformers import (
    MBartTokenizer,
    MBartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)

# --- 配置 ---
MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"
DATA_DIR = "D:/mBART-50/plusdata"
OUTPUT_DIR = "./mbart_baseline_ckpt"
SRC_LANG = "de_DE"
TGT_LANG = "de_DE"
MAX_SRC_LEN = 128
MAX_TGT_LEN = 64

# --- Tokenizer ---
tokenizer = MBartTokenizer.from_pretrained(MODEL_NAME, src_lang=SRC_LANG, tgt_lang=TGT_LANG)

# --- 加载数据 ---
raw = load_dataset("json", data_files={
    "train": f"{DATA_DIR}/train.jsonl",
    "dev": f"{DATA_DIR}/dev.jsonl",
    "test": f"{DATA_DIR}/test.jsonl"
})

def preprocess(batch):
    src = tokenizer(batch["input"], truncation=True, padding="max_length", max_length=MAX_SRC_LEN)
    tgt = tokenizer(batch["target"], truncation=True, padding="max_length", max_length=MAX_TGT_LEN)
    return {
        "input_ids": src["input_ids"],
        "attention_mask": src["attention_mask"],
        "labels": tgt["input_ids"]
    }

tok = raw.map(preprocess, batched=True, remove_columns=raw["train"].column_names)
tok.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# --- Data collator ---
collator = DataCollatorForSeq2Seq(tokenizer, model=None)

# --- Metric ---
bleu = evaluate.load("sacrebleu")

def compute_metrics(eval_pred):
    preds, labels = eval_pred.predictions, eval_pred.label_ids
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(
        [[t if t != -100 else tokenizer.pad_token_id for t in l] for l in labels],
        skip_special_tokens=True
    )
    return {
        f"bleu{n}": bleu.compute(predictions=decoded_preds, references=[[x] for x in decoded_labels], max_order=n)["score"]
        for n in [1, 2, 3, 4]
    }

# --- 模型和训练器 ---
model = MBartForConditionalGeneration.from_pretrained(MODEL_NAME)

args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=8,
    fp16=True,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_bleu4",
    greater_is_better=True,
    num_train_epochs=5,
    learning_rate=3e-5,
    predict_with_generate=True,
    generation_max_length=MAX_TGT_LEN,
    generation_num_beams=1
)

trainer = Seq2SeqTrainer(
    model=model,
    args=args,
    train_dataset=tok["train"],
    eval_dataset=tok["dev"],
    tokenizer=tokenizer,
    data_collator=collator,
    compute_metrics=compute_metrics
)

if __name__ == "__main__":
    trainer.train()
    print("Best Dev BLEU-4:", trainer.state.best_metric)
    print("Test Set Metrics:", trainer.predict(tok["test"]).metrics)
