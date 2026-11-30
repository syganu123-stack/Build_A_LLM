import time
import re
import codecs
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
torch.set_num_threads(2)

DEVICE = "cpu"
CONTEXT = 32
EMBED = 64
HEADS = 4
LAYERS = 2
BATCH = 8
LR = 0.001
SECONDS = 60

data = torch.load(
    "training_tokens.pt",
    map_location="cpu",
    weights_only=True
)

vocab = json.loads(
    Path("vocabulary.json").read_text()
)

VOCAB = len(vocab)
encoder = tiktoken.get_encoding("o200k_base")

corpus = Path("fineweb_corpus.txt").read_text(
    encoding="utf-8"
)

expected = encoder.encode(corpus)

try:
    raw = Path("fineweb_tokens.txt").read_text()
    saved = [
        int(x) for x in re.split(r"[\s,\[\]]+", raw)
        if x
    ]
except (ValueError, FileNotFoundError):
    saved = []

if saved != expected:
    saved = expected
    Path("fineweb_tokens.txt").write_text(
        json.dumps(saved)
    )

assert encoder.decode(saved) == corpus

vocab = sorted(set(saved))
VOCAB = len(vocab)

mapping = {t: i for i, t in enumerate(vocab)}

data = torch.tensor(
    [mapping[t] for t in saved],
    dtype=torch.long
)

selected = json.loads(
    Path("selected_prompt.json").read_text()
)

prompt = selected["beginning"]
prompt_ids = encoder.encode(prompt)

assert all(t in mapping for t in prompt_ids)

print("CORPUS AND TOKEN VALIDATION: PASS")
print("Fixed prompt:", prompt)
print("Generation seed: 42")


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


model = TinyTransformer().to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=LR
)


def get_batch():
    starts = torch.randint(
        0, len(data) - CONTEXT, (BATCH,)
    )

    x = torch.stack([
        data[i:i + CONTEXT] for i in starts
    ])

    y = torch.stack([
        data[i + 1:i + CONTEXT + 1]
        for i in starts
    ])

    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def generate(length=40):
    model.eval()

    rng = torch.Generator(device="cpu")
    rng.manual_seed(42)

    x = torch.tensor(
        [[mapping[t] for t in prompt_ids]],
        dtype=torch.long
    )

    decoder = codecs.getincrementaldecoder(
        "utf-8"
    )(errors="replace")

    print(prompt, end="", flush=True)

    for _ in range(length):

        logits = model(x[:, -CONTEXT:])

        probabilities = F.softmax(
            logits[:, -1, :], dim=-1
        )

        next_token = torch.multinomial(
            probabilities, 1, generator=rng
        )

        x = torch.cat((x, next_token), dim=1)

        original_id = vocab[next_token.item()]

        piece = decoder.decode(
            encoder.decode_single_token_bytes(
                original_id
            )
        )

        print(piece, end="", flush=True)

    print(decoder.decode(b"", final=True),
          flush=True)

    original_ids = [
        vocab[i] for i in x[0].tolist()
    ]

    model.train()

    return encoder.decode(original_ids)


parameters = sum(
    p.numel() for p in model.parameters()
)

print("Device:", DEVICE)
print("Vocabulary:", VOCAB)
print("Model parameters:", parameters)

samples = []

before = generate()
samples.append(("Before training", before))

print("\nBEFORE TRAINING:")
print(repr(before))

history = []
step = 0

start = time.perf_counter()

while time.perf_counter() - start < SECONDS:

    x, y = get_batch()

    logits = model(x)

    loss = F.cross_entropy(
        logits.reshape(-1, VOCAB),
        y.reshape(-1)
    )

    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    optimizer.step()

    step += 1

    elapsed = time.perf_counter() - start
    speed = step * BATCH * CONTEXT / elapsed

    history.append([
        step,
        loss.item(),
        elapsed,
        speed
    ])

    if step == 1 or step % 20 == 0:

        print(
            f"Step {step} | "
            f"Loss {loss.item():.4f} | "
            f"Time {elapsed:.2f}s | "
            f"Tokens/s {speed:.2f}",
            flush=True
        )

    if step % 20 == 0:
        sample = generate()
        samples.append((f"Step {step}", sample))
        print("Sample:", repr(sample), flush=True)


duration = time.perf_counter() - start

after = generate()
samples.append(("After training", after))

print("\nAFTER TRAINING:")
print(repr(after))

with open(
    "training_log.csv", "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "step",
        "loss",
        "elapsed_seconds",
        "tokens_per_second"
    ])

    writer.writerows(history)


with open(
    "generated_samples.txt", "w",
    encoding="utf-8"
) as f:

    for label, sample in samples:
        f.write(label + "\n")
        f.write(repr(sample) + "\n\n")


torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "context": CONTEXT,
        "embedding": EMBED,
        "heads": HEADS,
        "layers": LAYERS
    },
    "tiny_transformer.pt"
)


plt.figure(figsize=(10, 5))

plt.plot(
    [row[0] for row in history],
    [row[1] for row in history]
)

plt.xlabel("Training step")
plt.ylabel("Cross-entropy loss")
plt.title("Tiny Transformer Training Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("training_loss.png", dpi=200)
plt.close()


summary = {
    "device": DEVICE,
    "parameters": parameters,
    "vocabulary_size": VOCAB,
    "training_steps": step,
    "training_seconds": duration,
    "initial_loss": history[0][1],
    "final_loss": history[-1][1],
    "random_seed": 42
}

Path("training_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nTRAINING SUMMARY")
print("Training steps:", step)
print("Training seconds:", round(duration, 2))
print("Initial loss:", round(history[0][1], 4))
print("Final loss:", round(history[-1][1], 4))

print("MODEL TRAINING: COMPLETE")
print("MODEL CHECKPOINT: SAVED")
print("TRAINING LOG: SAVED")
print("LOSS CHART: SAVED")
print("GENERATED SAMPLES: SAVED")
