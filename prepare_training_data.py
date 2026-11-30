from pathlib import Path
import re
import json
import torch

text = Path("fineweb_tokens.txt").read_text()

tokens = [
    int(x) for x in re.split(r"[\s,\[\]]+", text)
    if x
]

vocab = sorted(set(tokens))

token_to_id = {
    token: i for i, token in enumerate(vocab)
}

encoded = [token_to_id[t] for t in tokens]

assert len(tokens) == 4731
assert len(vocab) == 1814
assert [vocab[i] for i in encoded] == tokens

data = torch.tensor(encoded, dtype=torch.long)

torch.save(data, "training_tokens.pt")

Path("vocabulary.json").write_text(
    json.dumps(vocab, indent=2)
)

print("Original tokens:", len(tokens))
print("Vocabulary size:", len(vocab))
print("Minimum compact ID:", min(encoded))
print("Maximum compact ID:", max(encoded))
print("TOKEN REMAPPING: PASS")
print("TRAINING DATA: PASS")
