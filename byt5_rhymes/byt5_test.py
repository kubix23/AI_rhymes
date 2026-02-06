import torch
import re
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "byt5_rhymes_trained"
TEST_DATA_PATH = "test_rhymes.csv"


def clean_output(text):
    text = re.sub(r'<extra_id_\d+>', '', text)
    return text.strip().lower()

def run_evaluation():
    if not os.path.exists(MODEL_PATH):
        print(f"model not found in '{MODEL_PATH}'")
        return

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    with open(TEST_DATA_PATH, "r", encoding="utf-8") as f:
        test_lines = [l.strip() for l in f if l.strip()]

    rhyme_hits = 0
    total = len(test_lines)

    print("="*85)

    for line in test_lines:
        parts = line.split("|")
        target_word = parts[-1].strip()
        prompt = "|".join(parts[:-1]) + "|<extra_id_0>"

        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=15,
                num_beams=4,
                early_stopping=True
            )

        prediction = tokenizer.decode(outputs[0], skip_special_tokens=True)
        pred_clean = clean_output(prediction)
        tgt_clean = target_word.lower()

        is_rhyme = pred_clean[-3:] == tgt_clean[-3:] if len(pred_clean) >= 3 else False

        if is_rhyme:
            rhyme_hits += 1

        print(f"{prompt}\n - target: {tgt_clean}, prediction: {pred_clean}, is rhyme: {is_rhyme}")

    print("="*85)
    print(f"Rhyme Match (3 char): {rhyme_hits}/{total} ({rhyme_hits/total:.1%})")
    print("="*85)

if __name__ == "__main__":
    run_evaluation()