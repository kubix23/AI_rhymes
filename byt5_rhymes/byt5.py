import random
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

MODEL_NAME = "google/byt5-small"
MASK_TOKEN = "<extra_id_0>"

LR = 5e-5
EPOCHS = 3
BATCH_SIZE = 8
MAX_LEN = 128

def load_rhymes(path="rhymes.csv", n_samples=None):
    with open(path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    random.shuffle(lines)
    return lines[:n_samples] if n_samples else lines


def build_t5_example(line):
    words = line.split("|")

    if len(words) < 2:
        return None, None

    # losujemy ile masek (min 1, max len-1)
    n_masks = random.randint(1, max(1, len(words) - 1))
    mask_indices = random.sample(range(len(words)), n_masks)

    input_words = words.copy()
    target_parts = []

    for i, idx in enumerate(sorted(mask_indices)):
        input_words[idx] = f"<extra_id_{i}>"
        target_parts.append(f"<extra_id_{i}> {words[idx]}")

    input_text = "|".join(input_words)
    target_text = " ".join(target_parts)

    return input_text, target_text


def train(model, tokenizer, sequences):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train()

    for epoch in range(EPOCHS):
        random.shuffle(sequences)
        total_loss = 0.0

        batches = [
            sequences[i:i + BATCH_SIZE]
            for i in range(0, len(sequences), BATCH_SIZE)
        ]

        for batch in batches:
            examples = [build_t5_example(x) for x in batch]
            examples = [(i, t) for i, t in examples if i is not None]

            if not examples:
                continue

            inputs, targets = zip(*examples)

            inputs_tok = tokenizer(
                list(inputs),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LEN
            ).to(DEVICE)

            targets_tok = tokenizer(
                list(targets),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LEN
            ).input_ids.to(DEVICE)

            outputs = model(
                input_ids=inputs_tok.input_ids,
                attention_mask=inputs_tok.attention_mask,
                labels=targets_tok
            )

            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.save_pretrained(f"model_versions/byt5_rhyme_epoch_{epoch+1}")
        tokenizer.save_pretrained(f"model_versions/byt5_rhyme_epoch_{epoch+1}")
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss / len(batches):.4f}")

    model.save_pretrained("byt5_rhymes_trained")
    tokenizer.save_pretrained("byt5_rhymes_trained")
    print("Model saved to byt5_rhymes_trained/")

def main():
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)

    sequences = load_rhymes("rhymes.csv")
    print(f"Loaded {len(sequences)} rhyme lines")

    train(model, tokenizer, sequences)

    print("training finished")


if __name__ == "__main__":
    main()