from pathlib import Path
import json
import re
import tiktoken

encoder = tiktoken.get_encoding("o200k_base")

corpus = Path("fineweb_corpus.txt").read_text(
    encoding="utf-8"
)

vocab = set(json.loads(
    Path("vocabulary.json").read_text()
))

sky_prompt = "The sky is"
sky_ids = encoder.encode(sky_prompt)

missing = [t for t in sky_ids if t not in vocab]

print("Sky prompt:", sky_prompt)
print("Sky prompt token IDs:", sky_ids)
print("Missing token IDs:", missing)

if not missing:
    print("SKY PROMPT: SUPPORTED")
else:
    print("SKY PROMPT: NOT SUPPORTED")

sentences = re.split(r"(?<=[.!?])\s+", corpus)

selected = None

for sentence in sentences:

    sentence = sentence.strip()
    words = sentence.split()

    if len(words) < 10:
        continue

    if not sentence[0].isalpha():
        continue

    beginning = " ".join(words[:5])

    if beginning not in sentence:
        continue

    ids = encoder.encode(beginning)

    if all(t in vocab for t in ids):

        selected = {
            "sentence": sentence,
            "beginning": beginning,
            "token_ids": ids,
            "random_seed": 42
        }

        break

assert selected is not None
assert selected["sentence"] in corpus

Path("selected_prompt.json").write_text(
    json.dumps(selected, indent=2),
    encoding="utf-8"
)

print("\nSelected sentence:")
print(selected["sentence"])

print("\nSentence beginning:")
print(selected["beginning"])

print("\nPROMPT VOCABULARY CHECK: PASS")
print("SENTENCE SELECTION: PASS")
