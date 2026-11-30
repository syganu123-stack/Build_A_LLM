from pathlib import Path
import json

corpus = Path("fineweb_corpus.txt").read_text(
    encoding="utf-8"
)

results = json.loads(
    Path("100_completions.json").read_text(
        encoding="utf-8"
    )
)

def normalise(text):
    return " ".join(text.split())

corpus = normalise(corpus)

exact_matches = 0
partial_matches = 0
window = 10

for row in results:

    completion = normalise(row["completion"])

    exact = bool(completion) and completion in corpus

    words = completion.split()

    phrases = [
        " ".join(words[i:i + window])
        for i in range(len(words) - window + 1)
    ]

    partial = any(
        phrase in corpus for phrase in phrases
    )

    row["exact_corpus_match"] = exact
    row["ten_word_match"] = partial

    exact_matches += int(exact)
    partial_matches += int(partial)

summary = {
    "total_completions": len(results),
    "unique_completions": len(set(
        r["completion"] for r in results
    )),
    "exact_corpus_matches": exact_matches,
    "ten_word_matches": partial_matches,
    "exact_match_percentage":
        100 * exact_matches / len(results),
    "ten_word_match_percentage":
        100 * partial_matches / len(results)
}

Path("completion_analysis.json").write_text(
    json.dumps(summary, indent=2)
)

Path("analysed_completions.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

for key, value in summary.items():
    print(key, ":", value)

print("COMPLETION ANALYSIS: COMPLETE")
