import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "byt5_rhymes_trained"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()


def fill_mask(prompt, max_new_tokens=10):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)


tests = [
    "spreadach|offroadach|<extra_id_0>|feijoadach|Whiteheadach|offroadach",
    "quadu|<extra_id_0>|offroadu|off roadu|bogheadu|spreadu",
    "offroadów|leadów|<extra_id_0>|off-roadów|off roadów|skinheadów",
    "fiziów|kneziów|witeziów|paziów|Wlaziów|kniaziów",
    "ziół|ziół|trójziół|zimoziół|zimoziół|krowiziół"
]

for t in tests:
    print("=" * 60)
    print("PROMPT:", t)
    print("MODEL :", fill_mask(t))
