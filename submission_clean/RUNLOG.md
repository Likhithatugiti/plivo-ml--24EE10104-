# RUNLOG

## Run 1 - Baseline inspection

- Hypothesis: the starter byte-level tokenizer wastes context on Hindi because each Devanagari character usually becomes three UTF-8 byte tokens.
- Change: inspected the baseline code and assignment constraints before training changes.
- Dev bpb before: not measured in this environment.
- Dev bpb after: not applicable.
- Conclusion: tokenizer efficiency was the highest-impact low-risk change because scoring is bits per byte while context is measured in tokens.

## Run 2 - Smoke test with char+byte tokenizer and larger model

- Hypothesis: a trained character vocabulary plus 256 byte fallback will remain lossless while reducing token count on mixed English/Hindi text.
- Change: added `CharByteTokenizer`, saved `tokenizer.json`, enabled weight tying, increased context initially, and added AdamW with warmup/cosine decay and gradient clipping.
- Dev bpb before: not measured.
- Dev bpb after: not measured; smoke run only.
- Result: tokenizer round-trip passed on arbitrary UTF-8 text, vocab size became 913, and the model stayed under the 2M cap.
- Conclusion: the tokenizer approach was valid, but the first compute-heavy configuration was too slow on CPU.

## Run 3 - CPU-safe final configuration

- Hypothesis: keeping the tokenizer improvement while using `block_size=192`, `n_embd=160`, `batch=8`, and tied embeddings will train within the wall-clock budget and remain below the parameter cap.
- Change: reduced context and width from the heavier attempt, kept AdamW, warmup/cosine learning rate schedule, weight decay, dropout, and gradient clipping.
- Dev bpb before: not measured from the original starter.
- Dev bpb after: 2.4615 on `dev_eval.txt`.
- Result: final checkpoint has 1,414,240 parameters, 2,000 recorded optimizer steps, and train loss fell from 6.8461 to 2.3672.
- Conclusion: the final setup is a clean, valid CPU-only submission. The main gain should come from lossless character tokenization for Hindi plus more stable optimization.
