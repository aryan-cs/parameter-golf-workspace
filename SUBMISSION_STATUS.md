# Submission Status

## Validated Local Best

Current validated local package:

- Submission package:
  `/home/aryang9/sandbox/parameter-golf/records/track_10min_16mb/2026-04-08_PR1413_SP8192_QK5_LegalTTT_1.0842`
- Source archived run:
  kept under `.archive/run-snapshots/`
- Source exact legal-TTT log:
  retained in the archived source run

Promoted metrics:

- Exact `val_bpb`: `1.08418021`
- Artifact bytes: `15,968,912`
- Total submission package bytes: `15,987,393`

Packaging note:

- The clean tracked submission package has already been generated and validated.
- The archived run directory remains as provenance only.

## Public Frontier Check

As of `2026-04-12`, the official `openai/parameter-golf` README leaderboard shows:

- `1.0810` on `2026-04-09`
- `1.0822` on `2026-04-08`
- `1.0828` on `2026-04-06`

That means the validated local package at `1.08418021` is behind the current public frontier.

## Decision

- Keep this package as the best fully validated local baseline.
- Do not submit it as a new record claim while the public frontier remains lower.
- Continue work on a stronger candidate before copying anything into the final submission repo.

## Not Promoted

The later full-cap rerun is not the chosen submission:

- Exact result from its final log:
  `legal_ttt_exact val_bpb:1.10122655`

Reason:

- It is materially worse than `1.08418021`

## Relevant Files

- Submission package metadata:
  `/home/aryang9/sandbox/parameter-golf/records/track_10min_16mb/2026-04-08_PR1413_SP8192_QK5_LegalTTT_1.0842/submission.json`
- Submission package log extract:
  `/home/aryang9/sandbox/parameter-golf/records/track_10min_16mb/2026-04-08_PR1413_SP8192_QK5_LegalTTT_1.0842/train_and_exact_log.txt`
- Source logs:
  retained in the archived source run under `.archive/run-snapshots/`

## Next Step

Stage and validate a stronger frontier candidate, then promote only if it beats the current public bar with a reproducible package.
