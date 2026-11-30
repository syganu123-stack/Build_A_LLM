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


results = []

for i in range(100):

    start = torch.randint(
        0, len(data) - 8 + 1, (1,)
    ).item()

    prompt = data[start:start + 8]

    completion = generate(prompt, 50)

    results.append({
        "completion_id": i + 1,
        "prompt_start_index": start,
        "prompt": decode(prompt.tolist()),
        "completion": decode(completion),
        "generated_tokens": len(completion)
    })

    if (i + 1) % 10 == 0:
        print(
            f"Completed {i + 1}/100",
            flush=True
        )


with open(
    "100_completions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


Path("100_completions.json").write_text(
    json.dumps(
        results,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


with open(
    "100_completions.txt",
    "w",
    encoding="utf-8"
) as f:

    for row in results:

        f.write(
            f"Completion {row['completion_id']}\n"
        )

        f.write(
            f"Prompt: {row['prompt']}\n"
        )

        f.write(
            f"Generated: {row['completion']}\n"
        )

        f.write("-" * 60 + "\n\n")


assert len(results) == 100

assert all(
    r["generated_tokens"] == 50
    for r in results
)

print("\nTotal completions:", len(results))
print("Tokens per completion: 50")

print("100 COMPLETIONS GENERATED: PASS")
print("CSV FILE: SAVED")
print("JSON FILE: SAVED")
print("TEXT FILE: SAVED")
