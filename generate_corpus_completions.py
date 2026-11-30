from pathlib import Path
import csv
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken

torch.manual_seed(123)
torch.set_num_threads(2)

checkpoint = torch.load(
    "tiny_transformer.pt",
    map_location="cpu",
    weights_only=True
)

vocab = checkpoint["vocab"]
VOCAB = len(vocab)
CONTEXT = checkpoint["context"]
EMBED = checkpoint["embedding"]
HEADS = checkpoint["heads"]
LAYERS = checkpoint["layers"]

encoder = tiktoken.get_encoding("o200k_base")

data = torch.load(
    "training_tokens.pt",
    map_location="cpu",
    weights_only=True
)

class TinyTransformer(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            VOCAB, EMBED
        )

        self.position_embedding = nn.Embedding(
            CONTEXT, EMBED
        )

        layer = nn.TransformerEncoderLayer(
            d_model=EMBED,
            nhead=HEADS,
            dim_feedforward=256,
            dropout=0.0,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=LAYERS
        )

        self.output = nn.Linear(EMBED, VOCAB)

    def forward(self, x):
        length = x.size(1)

        positions = torch.arange(
            length, device=x.device
        )

        h = (
            self.token_embedding(x)
            + self.position_embedding(positions)
        )

        mask = torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=x.device
            ),
            diagonal=1
        )

        h = self.transformer(h, mask=mask)

        return self.output(h)


model = TinyTransformer()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("MODEL CHECKPOINT LOADED: PASS")


def decode(ids):
    return encoder.decode(
        [vocab[i] for i in ids]
    )


@torch.no_grad()
def generate(prompt, length=50):

    x = prompt.reshape(1, -1)

    for _ in range(length):

        logits = model(x[:, -CONTEXT:])

        probabilities = F.softmax(
            logits[:, -1, :], dim=-1
        )

        next_token = torch.multinomial(
            probabilities, 1
        )

        x = torch.cat(
            (x, next_token), dim=1
        )

    return x[0, len(prompt):].tolist()



import re

corpus = Path("fineweb_corpus.txt").read_text(
    encoding="utf-8"
)

mapping = {t: i for i, t in enumerate(vocab)}

sky_ids = encoder.encode("The sky is")
missing = [t for t in sky_ids if t not in mapping]

print("Sky prompt missing tokens:", missing)

Path("sky_prompt_limitation.txt").write_text(
    "Prompt: The sky is\\n"
    f"Missing token IDs: {missing}\\n"
    "The prompt cannot be generated using "
    "the saved compact vocabulary.\\n"
)

selected = json.loads(
    Path("selected_prompt.json").read_text()
)

sentence = selected["sentence"]
beginning = selected["beginning"]

candidates = [sentence] + re.split(
    r"(?<=[.!?])\\s+", corpus
)

found = False

for candidate in candidates:
    candidate = candidate.strip()

    if candidate not in corpus:
        continue

    words = candidate.split()

    if len(words) < 10:
        continue

    if candidate == sentence:
        opening = beginning
    else:
        opening = " ".join(words[:5])

    if not candidate.startswith(opening):
        continue

    ids = encoder.encode(opening)

    if all(t in mapping for t in ids):
        sentence = candidate
        beginning = opening
        found = True
        break

assert found, "No supported sentence found"

prompt = torch.tensor(
    [mapping[t] for t in ids],
    dtype=torch.long
)

results = []

print("Selected sentence:", sentence)
print("Fixed beginning:", beginning)
print("PROMPT VOCABULARY CHECK: PASS")

for i in range(100):

    completion = generate(prompt, 50)

    results.append({
        "completion_id": i + 1,
        "prompt": beginning,
        "completion": decode(completion),
        "generated_tokens": len(completion)
    })

    if (i + 1) % 10 == 0:
        print(f"Completed {i + 1}/100",
              flush=True)

with open(
    "corpus_completions.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("Selected sentence:\\n")
    f.write(sentence + "\\n\\n")

    f.write("Sentence beginning:\\n")
    f.write(beginning + "\\n\\n")

    for r in results:

        f.write(
            f"Completion {r['completion_id']}\\n"
        )

        f.write(
            beginning + r["completion"] + "\\n\\n"
        )

Path("corpus_completions.json").write_text(
    json.dumps(results, indent=2,
               ensure_ascii=False),
    encoding="utf-8"
)

assert len(results) == 100

assert all(
    r["prompt"] == beginning
    for r in results
)

assert all(
    r["generated_tokens"] == 50
    for r in results
)

print("TOTAL COMPLETIONS:", len(results))
print("FIXED PROMPT VALIDATION: PASS")
print("CORPUS COMPLETIONS: PASS")
print("corpus_completions.txt: SAVED")
