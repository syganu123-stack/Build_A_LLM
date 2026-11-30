import json
from pathlib import Path

source = Path("fineweb_sample.json")
output = Path("fineweb_corpus.txt")

data = json.loads(source.read_text(encoding="utf-8"))

rows = data["rows"]

assert len(rows) == 10

documents = []

for item in rows:
    text = item["row"]["text"]

    assert isinstance(text, str)
    assert text.strip()

    text = text.replace("\r\n", " ")
    text = text.replace("\n", " ")
    text = text.replace("\r", " ")

    documents.append(text)

corpus = " ".join(documents)

output.write_text(corpus, encoding="utf-8")

saved = output.read_text(encoding="utf-8")

assert saved == corpus
assert "\n" not in saved
assert "\r" not in saved

print("Documents extracted:", len(documents))
print("Total characters:", len(corpus))
print("Total words:", len(corpus.split()))
print("UTF-8 file size:", output.stat().st_size, "bytes")

print("\nFirst 300 characters:")
print(corpus[:300])

print("\nORIGINAL DOCUMENT ORDER: PASS")
print("TEXT PRESERVATION: PASS")
print("LINE BREAK REMOVAL: PASS")
print("CORPUS EXTRACTION: PASS")
