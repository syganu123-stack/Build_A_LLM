# Base Language Model versus AI Assistant

Date: 30 November 2026

## Models

Base model: HuggingFaceTB/SmolLM2-135M
Mode: Completion

Assistant: HuggingFaceTB/SmolLM2-135M-Instruct
Mode: Chat

## Mathematics Experiment

Prompt: What is 2+2?

| Run | Base model | Instruct model |
|---|---|---|
| 1 | Partially correct | Correct |
| 2 | Incorrect | Correct |
| 3 | Incorrect | Partially correct |

Fully correct responses:
Base model: 0/3
Instruct model: 2/3

The first two Instruct responses were identical
according to the experimenter's observation.
Only one screenshot of that identical response
was retained.

## Paris Landmarks Experiment

Prompt:
Here is my top 10 list of landmarks to see in Paris:

Both models were tested three times.

The base model generated irrelevant information,
geographical errors and inconsistent lists.

The Instruct model generated more structured
responses but still produced factual errors
and incomplete lists.

## Conversation Prompting

Prompt: Why is the sky blue?

Without conversation context, the base model
generated a partially correct explanation followed
by unrelated information.

With Human and Assistant conversation examples,
the model imitated the conversation structure
but still produced inaccurate information.

The experiment demonstrates in-context learning
without updating model weights.

## Knowledge Cutoff

The model generated answers concerning the
2020 and 2026 Nobel Prizes in Economic Sciences.

The 2020 response was incorrect.
The actual winners were Paul R. Milgrom
and Robert B. Wilson.

Official source:
https://www.nobelprize.org/prizes/economic-sciences/2020/summary/

The 2026 response was also incorrect.

The actual winners were Robert E. Hall and
Michael Woodford, recognised for their research
on the microeconomic foundations of
macroeconomic stabilisation.

Official announcement: 12 October 2026.

Source: Royal Swedish Academy of Sciences
https://www.kva.se/en/news/the-prize-in-economic-sciences-2026/

Both Nobel Prize responses were incorrect.
This demonstrates that hallucinations can occur
for both historical and recent events.

## Conclusion

The Instruct model demonstrated better instruction
following in the mathematics experiment.

However, both models generated unreliable
information in some responses.

Instruction tuning can improve assistant behaviour
but does not eliminate hallucinations.

The experiments involve only two small models
and a limited number of prompts.

## Evidence

All retained experimental screenshots are stored
in evidence/section_4/.
