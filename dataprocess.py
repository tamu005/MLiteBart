import os
import pandas as pd
import json

def process_csv(input_csv_path, output_jsonl_path):
    df = pd.read_csv(input_csv_path, sep='|')
    records = []

    for _, row in df.iterrows():
        text = str(row["translation"]).strip().lower()
        gloss = str(row["orth"]).strip().lower()

        if not text or not gloss:
            continue

        records.append({
            "id": row["name"],
            "text": text,
            "gloss": gloss,
            "gloss_len_labels": len(gloss.split())
        })

    os.makedirs(os.path.dirname(output_jsonl_path), exist_ok=True)

    with open(output_jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ Saved {len(records)} samples to {output_jsonl_path}")

def main():
    input_base = r"D:\mBART-50\Data"
    output_base = r"D:\mBART-50\processdata"

    files = {
        "train": "PHOENIX-2014-T.train.corpus.csv",
        "dev": "PHOENIX-2014-T.dev.corpus.csv",
        "test": "PHOENIX-2014-T.test.corpus.csv"
    }

    for split, filename in files.items():
        input_path = os.path.join(input_base, filename)
        output_path = os.path.join(output_base, f"{split}.jsonl")
        process_csv(input_path, output_path)

if __name__ == "__main__":
    main()
