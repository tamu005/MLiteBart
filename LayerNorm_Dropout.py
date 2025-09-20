import os
import json
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    MBartForConditionalGeneration,
    MBart50TokenizerFast,
    AdapterConfig,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)
from transformers.modeling_outputs import Seq2SeqLMOutput
from evaluate import load as load_metric
from transformers.trainer_callback import TrainerCallback

# ----------------------- 设置路径 -----------------------
data_path = r"D:/mBART-50/posdata"
dataset = load_dataset("json", data_files={
    "train": os.path.join(data_path, "train.jsonl"),
    "validation": os.path.join(data_path, "dev.jsonl"),
    "test": os.path.join(data_path, "test.jsonl")
})

# ----------------------- 加载模型与分词器 -----------------------
model_name = r"D:/mBART-50/models/facebook_mbart50"
tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
tokenizer.src_lang = "de_DE"
tokenizer.tgt_lang = "de_DE"

base_model = MBartForConditionalGeneration.from_pretrained(model_name)

# ----------------------- 加 Adapter -----------------------
adapter_config = AdapterConfig(
    mh_adapter=True,
    output_adapter=True,
    reduction_factor=16,
    non_linearity="relu"
)
base_model.add_adapter("phoenix", config=adapter_config)
base_model.train_adapter("phoenix")

# ----------------------- 简化模型 + LayerNorm + Dropout -----------------------
class MBartAdapterWithNorm(MBartForConditionalGeneration):
    def __init__(self, model):
        super().__init__(config=model.config)
        self.model = model
        self.pre_ln = nn.LayerNorm(model.config.d_model)
        self.pre_dropout = nn.Dropout(p=0.1)

    def forward(self, input_ids, attention_mask, labels=None, decoder_input_ids=None, **kwargs):
        inputs_embeds = self.model.model.encoder.embed_tokens(input_ids)
        inputs_embeds = self.pre_ln(inputs_embeds)
        inputs_embeds = self.pre_dropout(inputs_embeds)

        outputs = self.model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            decoder_input_ids=decoder_input_ids,
            output_hidden_states=True,
            return_dict=True,
            **kwargs
        )

        return Seq2SeqLMOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            decoder_hidden_states=outputs.decoder_hidden_states,
            decoder_attentions=outputs.decoder_attentions,
            cross_attentions=outputs.cross_attentions,
            encoder_last_hidden_state=outputs.encoder_last_hidden_state,
            encoder_hidden_states=outputs.encoder_hidden_states,
            encoder_attentions=outputs.encoder_attentions,
        )

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

model = MBartAdapterWithNorm(base_model)

# ----------------------- 数据预处理 -----------------------
def preprocess(example):
    inputs = tokenizer(example["text"], max_length=128, truncation=True)
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(example["gloss"], max_length=64, truncation=True)
    inputs["labels"] = labels["input_ids"]
    return inputs

dataset = dataset.map(preprocess, batched=False)

# ----------------------- 自定义 Collator -----------------------
class CustomCollator:
    def __init__(self, tokenizer, model):
        self.collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    def __call__(self, features):
        return self.collator(features)

# ----------------------- 计算 BLEU 分数 -----------------------
bleu = load_metric("sacrebleu")
bleu_ngram = load_metric("bleu")

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    preds = [[token_id for token_id in pred if token_id >= 0] for pred in preds]
    labels = [[token_id for token_id in label if token_id >= 0] for label in labels]
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    score_main = bleu.compute(predictions=decoded_preds, references=[[l] for l in decoded_labels])
    results = {"eval_bleu4": round(score_main["score"], 2)}
    for n in range(1, 5):
        score = bleu_ngram.compute(predictions=decoded_preds, references=[[l] for l in decoded_labels], max_order=n)["bleu"]
        results[f"eval_bleu{n}"] = round(score * 100, 2)
    return results

# ----------------------- 日志记录回调器 -----------------------
class EpochResultLogger(TrainerCallback):
    def __init__(self):
        self.epoch_log = []

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics:
            epoch = state.epoch
            log_entry = {"epoch": epoch}
            for k in metrics:
                if k.startswith("eval_bleu"):
                    log_entry[k] = metrics[k]
            self.epoch_log.append(log_entry)
            best_bleu = max(self.epoch_log, key=lambda x: x.get("eval_bleu4", 0))
            log_entry["is_best"] = (log_entry.get("eval_bleu4", -1) == best_bleu.get("eval_bleu4", -2))
            with open("bleu_log_with_norm_dropout.json", "w") as f:
                json.dump(self.epoch_log, f, indent=2)
            if log_entry["is_best"]:
                print(f"\nEpoch {epoch} is the best model! Evaluating on test set...")
                test_result = trainer.evaluate(eval_dataset=dataset["test"], metric_key_prefix="test")
                log_entry["test_bleu4"] = test_result.get("test_eval_bleu4", "N/A")
                log_entry["test_bleu1"] = test_result.get("test_eval_bleu1", "N/A")
                log_entry["test_bleu2"] = test_result.get("test_eval_bleu2", "N/A")
                log_entry["test_bleu3"] = test_result.get("test_eval_bleu3", "N/A")
                with open("bleu_log_with_norm_dropout.json", "w") as f:
                    json.dump(self.epoch_log, f, indent=2)
                print(f"Test BLEU-4 for epoch {epoch}: {log_entry['test_bleu4']}")

# ----------------------- 训练参数设置 -----------------------
training_args = Seq2SeqTrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    predict_with_generate=True,
    logging_dir="./logs",
    logging_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_bleu4",
    greater_is_better=True,
    num_train_epochs=30,
    fp16=True
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    tokenizer=tokenizer,
    data_collator=CustomCollator(tokenizer, model),
    compute_metrics=compute_metrics,
    callbacks=[EpochResultLogger()]
)

# ----------------------- 启动训练 -----------------------
if __name__ == "__main__":
    print(f"Using device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    trainer.train()
    print("\nEvaluating on dev set...")
    dev_result = trainer.evaluate(eval_dataset=dataset["validation"], metric_key_prefix="dev")
    with open("dev_bleu_result_with_norm_dropout.json", "w", encoding="utf-8") as f:
        json.dump(dev_result, f, indent=2)
    print("Dev BLEU-4:", dev_result.get("eval_bleu4", "N/A"))

    print("\nEvaluating on test set...")
    test_result = trainer.evaluate(eval_dataset=dataset["test"], metric_key_prefix="test")
    with open("test_bleu_result_with_norm_dropout.json", "w", encoding="utf-8") as f:
        json.dump(test_result, f, indent=2)
    print("Test BLEU-4:", test_result.get("test_eval_bleu4", "N/A"))
