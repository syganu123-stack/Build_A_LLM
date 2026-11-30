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



mapping = {t: i for i, t in enumerate(vocab)}

prompt_text = "The sky is"
ids = encoder.encode(prompt_text)

missing = [t for t in ids if t not in mapping]

if missing:
    message = (
        "Prompt: The sky is\n"
        "Status: Generation not possible\n"
        f"Missing token IDs: {missing}\n"
        "Reason: Tokens absent from trained vocabulary.\n"
    )

    Path("sky_prompt_limitation.txt").write_text(message)

    print(message)
    print("SKY PROMPT ATTEMPT: DOCUMENTED")

else:
    prompt = torch.tensor(
        [mapping[t] for t in ids]
    )

    outputs = [
        prompt_text + decode(generate(prompt, 50))
        for _ in range(100)
    ]

    Path("sky_completions.txt").write_text(
        "\n\n".join(outputs)
    )

    print("100 SKY COMPLETIONS: SAVED")
