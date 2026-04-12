# SP8192 Parallel Residual + Legal Hedge TTT

Staged non-record frontier candidate.

This lane starts from the validated local SP8192 legal-TTT stack and adds:

- PR1493-style per-block parallel residuals from a configurable start layer
- the stronger `3-5` loop segment schedule through launcher defaults
- a new legal streaming n-gram hedge during TTT evaluation

The hedge path is score-first and online: it only updates its cache with already-scored validation tokens, and it can be uncertainty-gated or run as a two-expert Hedge mix between neural and n-gram log-probabilities.

Status:

- code staged
- syntax generation path validated locally
- no promoted score yet
