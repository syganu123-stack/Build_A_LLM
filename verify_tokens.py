from pathlib import Path
import re
import tiktoken

corpus = Path("fineweb_corpus.txt").read_text(
    encoding="utf-8"
)

text = Path("fineweb_tokens.txt").read_text().strip()

saved_tokens = [
    int(x) for x in re.split(r"[\s,\[\]]+", text)
    if x
]

encoder = tiktoken.get_encoding("o200k_base")

generated_tokens = encoder.encode(corpus)

print("Tokenizer:", encoder.name)
print("Website tokens:", len(saved_tokens))
print("Python tokens:", len(generated_tokens))
print("Unique tokens:", len(set(generated_tokens)))

assert saved_tokens == generated_tokens
print("ALL TOKEN IDS MATCH: PASS")

decoded = encoder.decode(saved_tokens)

assert decoded == corpus
print("TEXT RECONSTRUCTION: PASS")

print("TOKENISATION VERIFICATION: PASS")
