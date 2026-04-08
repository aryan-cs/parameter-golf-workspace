# Parameter Golf Workspace

This repository is the local `1xH200` workspace used to produce and package a legal submission for the Parameter Golf competition.

The repo is not a clean mirror of the public challenge repo. It is a working submission workspace with local launchers, recovered run snapshots, and H200-specific helpers.

## Current Submission

The current leaderboard-targeted submission candidate is the local PR1413 rescue run:

- Record folder:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_proxybudget_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828`
- Exact legal-TTT score: `1.08418021`
- Artifact bytes: `15,968,912`
- Total submission bytes: `15,985,631`

This candidate is currently the one to submit if we are optimizing against the live website leaderboard rather than the stronger public PR1413 reference package.

Important packaging note:

- The archived run directory is provenance, not the final submission package.
- Before opening a PR or uploading a submission, create a clean package from that run and validate the clean package itself.

## H200 Equivalence

Organizer-approved timing conversion:

- Original challenge budget: `600s` on `8xH100`
- Equivalent local train budget: `4,615,816 ms` on `1xH200`

Current submission candidate timing:

- Train on `1xH200`: `4,511,317 ms`
- Train equivalent on `8xH100`: about `586.4s`
- Exact eval on `1xH200`: `1,978,188 ms`
- Eval equivalent on `8xH100`: about `257.1s`

So the current candidate is within the original timing limits under the approved H200-equivalence framing.

## Latest Follow-Up

The later full-cap PR1413 rerun finished, but it is not the promoted submission:

- Run folder:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_fullcap_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828`
- Exact legal-TTT score: `1.10122655`

That rerun is worse than the current fallback candidate, so it should not be used for submission.

## Start Here

- [`SUBMISSION_STATUS.md`](SUBMISSION_STATUS.md): current submission choice, compliance math, and promoted run paths.
- [`scripts/README.md`](scripts/README.md): curated script index for packaging and submission work.
- [`JOURNAL.md`](JOURNAL.md): chronological experiment log and recovery notes.

## Repo Map

- `SUBMISSION_STATUS.md`: current candidate and compliance summary.
- `README.md`: top-level workspace orientation.
- `JOURNAL.md`: chronological experiment history.
- `scripts/`: launchers, packaging helpers, salvage tools, and historical search scripts.
- `.archive/run-snapshots/`: recovered run folders and snapshot-local logs.
- `records/`: minimal tracked notes only; bulky local record artifacts are intentionally kept out of the tracked tree.
- `data/`: local tokenizer and dataset assets.
- `.state/`: local build/runtime caches that are safe to prune when they are not backing active data symlinks.

## Submission Workflow

Do not submit the archived run directory directly. Build and validate a clean submission package first:

```bash
python scripts/prepare_submission_metadata.py ...
python scripts/create_submission_snapshot.py --validate ...
python validate_submission.py /path/to/clean/submission/package
```

Check current Git state before opening a PR:

```bash
git status --short
git log --oneline -n 10
git push origin master
```

If another H200 follow-up is needed later, keep it separate from the submission candidate and only promote it after it beats `1.08418021` exactly.
