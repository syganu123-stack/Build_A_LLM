# Tiny Transformer Model Evaluation

## Training Results

The transformer was trained locally on a CPU for
60 seconds using 4,731 FineWeb tokens and a compact
vocabulary of 1,814 unique tokens.

The model completed 10,899 training updates.
The initial cross-entropy loss was 7.6756,
which decreased to 0.0885 by the end of training.

## Text Generation Results

The trained model generated 100 completions,
each containing 50 generated tokens.

All 100 completions were unique.

## Memorisation Analysis

82 out of 100 completions exactly matched passages
in the training corpus after whitespace normalisation.
All 100 completions contained at least one matching
sequence of ten consecutive words.

## Limitations

The results demonstrate successful learning of
training data patterns but also provide strong
evidence of memorisation.

The small training dataset and repeated training
updates likely contributed to this behaviour.

No independent test dataset was used, so the
model's ability to generalise remains unverified.

## Conclusion

The experiment demonstrates tokenisation,
transformer training, next-token prediction,
text generation and the risk of overfitting.
