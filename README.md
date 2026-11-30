# Build-A-LLM Assignment

## Course Information

University: University of Southern Denmark (SDU)
Course: AI in Accounting and Business
Programme: MSc Economics and Business Administration
Specialisation: Accounting and Finance

## Project Overview

This project explores how large language models
represent text, learn from training data, generate
responses, follow instructions and use external tools.

## Section 1 - Training Data

Ten documents were obtained from the FineWeb dataset.

Main files:
- fineweb_sample.json
- fineweb_corpus.txt
- extract_corpus.py

## Section 2 - Text Representation

The training text was examined using binary
representation, decimal byte values and tokenisation.

Results:
- Characters: 22044
- Words: 3591
- UTF-8 bytes: 22141
- Tokens: 4731
- Unique tokens: 1814

Main files:
- fineweb_bits.txt
- fineweb_bytes.txt
- fineweb_tokens.txt
- verify_tokens.py

## Section 3 - Transformer Training

A small causal transformer was trained locally
using PyTorch and CPU execution.

Final corrected experiment:
- Training duration: 60 seconds
- Training steps: 10868
- Initial loss: 7.6165
- Final loss: 0.1296
- Vocabulary size: 1814

One hundred completions were generated using
a fixed sentence beginning.

The prompt "The sky is" could not be used because
token ID 17307 was absent from the compact vocabulary.

Main files:
- train_transformer.py
- training_log.csv
- training_loss.png
- training_summary.json
- tiny_transformer.pt
- corpus_completions.txt
- generate_corpus_completions.py
- generate_sky_completions.py
- sky_prompt_limitation.txt

The initial experiment is preserved separately
in initial_experiment/.

## Section 4 - Base Model and Assistant

SmolLM2-135M and SmolLM2-135M-Instruct were
compared using mathematics, landmark generation,
conversation prompting and knowledge-cutoff tests.

Main report:
- base_vs_assistant.md

## Section 5 - Supervised Fine-Tuning

Three question-and-answer examples were extracted
from the OpenAssistant dataset.

This section demonstrates the preparation of
supervised fine-tuning examples rather than
actual fine-tuning.

Main files:
- conversations.json
- conversation_sources.json
- extract_conversations.py

## Section 6 - Hallucinations, Thinking and Tools

Experiments examined source-based factual answers,
assistant identity, numerical reasoning and
Python-assisted verification.

Main files:
- hallucination_experiment.md
- assistant_identity.md
- thinking_experiment.md
- verify_profit.py
- tool_use_experiment.md
- tool_verification.py

## Section 7 - Local Language Model

SmolLM2-135M-Instruct was downloaded and executed
locally using LM Studio on an Apple Silicon Mac.

Main files:
- local_model.png
- local_model_experiment.md

## Experimental Evidence

The evidence/ directory contains screenshots
of the experimental procedures and results.

## Reproducibility

Python version: 3.9.6

Install the required Python packages using:

    python -m pip install -r requirements.txt

The model was trained locally.
Training results may vary across hardware and runs.

## Limitations

The initial transformer experiment showed substantial
memorisation on the small training corpus. The corrected
experiment was not evaluated using the same memorisation test.

The experiments use a limited number of prompts
and therefore cannot establish general performance
across all language models.

## AI Assistance

See AI_ASSISTANCE.md for details of AI assistance
used during this project.
