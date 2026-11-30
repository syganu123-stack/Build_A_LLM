# Language Model Tool Use Experiment

Date: 30 November 2026
Assistant: ChatGPT
Mode: Instant

## Results

| Task | Without code | With Python | Correct answer |
|---|---|---|---|
| Decimal comparison | 9.9 | 9.9 | 9.9 |
| Count r in strawberry | 3 | 3 | 3 |
| Every third character of Ubiquitous | Uqts | Uqts | Uqts |

## Accuracy

Without code: 3/3 (100%)
With Python: 3/3 (100%)

## Python Code

print(max(9.11, 9.9))
print("strawberry".count("r"))
print("Ubiquitous"[::3])

## Conclusion

Both approaches produced correct answers.

Using executed Python code provides a systematic,
transparent and reproducible verification method.

No improvement in accuracy was observed because
the assistant already answered all three questions
correctly without code.

The experiment is limited to three simple tasks.
The results cannot establish that either approach
will always be accurate.
