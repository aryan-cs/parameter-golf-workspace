# SP8192 Parallel Residual + Legal Hedge TTT

Staged non-record frontier candidate.

This lane starts from the validated local SP8192 legal-TTT stack and adds:

- PR1493-style per-block parallel residuals from a configurable start layer
- the stronger `3-5` loop segment schedule through launcher defaults
- a new legal streaming n-gram hedge during TTT evaluation

The hedge path is score-first and online: it only updates its cache with already-scored validation tokens, and it can be uncertainty-gated or run as a two-expert Hedge mix between neural and n-gram log-probabilities.

Status:

- code staged
- packed smoke passed end to end, including quantization and `legal_ttt_ngram_exact`
- proxy launcher defaults aligned to the validated SP8192 budgeted lane
- no promoted score yet
