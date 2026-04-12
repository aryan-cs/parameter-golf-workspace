# Scripts Index

This directory contains both the current submission helpers and a large number of older search scripts kept for provenance.

If the goal is to submit the current leaderboard-targeted legal run, use the scripts below first.

## Current Submission Path

- [`../validate_submission.py`](../validate_submission.py): validate a submission folder before opening a PR.
- [`prepare_submission_metadata.py`](prepare_submission_metadata.py): rebuild submission-style metadata from logs.
- [`create_submission_snapshot.py`](create_submission_snapshot.py): package a clean submission-style folder from a dev run.
- [`salvage_packed_record_postprocess.py`](salvage_packed_record_postprocess.py): salvage or resume quantization / exact-eval postprocess from a saved run.
- [`salvage_legal_ttt_eval.py`](salvage_legal_ttt_eval.py): rerun exact legal-TTT scoring for an existing artifact.
- [`eval_quantized_artifact.py`](eval_quantized_artifact.py): evaluate an existing quantized artifact with a candidate `train_gpt.py` without retraining.

Recommended order for the current repo state:

1. Rebuild metadata from the promoted run logs.
2. Create a clean submission snapshot from the promoted run directory.
3. Validate the clean snapshot with [`../validate_submission.py`](../validate_submission.py).

## Current Frontier Lane

- [`generate_frontier_legalhedge_candidate.py`](generate_frontier_legalhedge_candidate.py): regenerate the staged parallel-residual + legal-hedge candidate from the validated packed legal-TTT source.
- [`frontier_parresid_legalhedge_exact.sh`](frontier_parresid_legalhedge_exact.sh): exact 8xH100 launcher for the staged frontier lane.
- [`frontier_parresid_legalhedge_proxy.sh`](frontier_parresid_legalhedge_proxy.sh): single-device equivalent-budget proxy launcher for the same lane.

## Current H200 PR1413 Helpers

- [`icrn_h200_upstream_pr1413_proxybudget.sh`](icrn_h200_upstream_pr1413_proxybudget.sh): the stricter proxy-budget PR1413 H200 launcher used for the promoted local candidate.
- [`icrn_h200_upstream_pr1413_proxy.sh`](icrn_h200_upstream_pr1413_proxy.sh): direct PR1413 H200 launcher.
- [`h100_upstream_pr1413_exact.sh`](h100_upstream_pr1413_exact.sh): exact upstream-style PR1413 launcher on `8xH100`.

## Data Prep

- [`setup_sp8192_prefix_data.sh`](setup_sp8192_prefix_data.sh): build or relink the `sp8192` dataset/tokenizer family.
- [`setup_sp4096_prefix_data.sh`](setup_sp4096_prefix_data.sh): build or relink the `sp4096` dataset/tokenizer family.

## Reporting

- [`summarize_record_runs.py`](summarize_record_runs.py): summarize one or more run logs.
- [`record_push_status.py`](record_push_status.py): older H200-first ranking helper kept for historical search state.

## Historical Search Scripts

Everything else here is historical search infrastructure:

- older H200 proxy launchers
- upstream PR reproductions
- candidate ladders
- queue helpers
- one-off patch scripts

Those scripts are intentionally retained because they document search history and recovery steps, but they are not part of the current submission path unless a new run replaces the promoted candidate in [`../SUBMISSION_STATUS.md`](../SUBMISSION_STATUS.md).
