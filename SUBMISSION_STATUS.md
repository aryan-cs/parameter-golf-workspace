# Submission Status

## Promoted Candidate

Current promoted leaderboard-targeted submission:

- Run folder:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_proxybudget_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828`
- Exact legal-TTT log:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_proxybudget_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828/logs/h200_upstream_pr1413_proxybudget_seed42_resume_legal_ttt_only.txt`

Promoted metrics:

- Exact `val_bpb`: `1.08418021`
- Artifact bytes: `15,968,912`
- Total submission bytes: `15,985,631`
- Local H200 train time: `4,511,317 ms`
- Local H200 exact eval time: `1,978,188 ms`

Packaging note:

- The archived run directory is not the final submission package.
- The clean submission package should be generated from this run before PR/submission so that only the required artifact, metadata, logs, and source files remain under the size limit.

## Compliance

Approved equivalence:

- `600s` on `8xH100`
- `4,615,816 ms` on `1xH200`

Promoted candidate under that conversion:

- Train equivalent: about `586.4s` on `8xH100`
- Eval equivalent: about `257.1s` on `8xH100`
- Size: under `16,000,000` bytes

This candidate is legal to submit under the approved H200 framing.

## Why This Candidate

This repo contains stronger public reference metadata for PR1413, but that is not the same thing as a local legal candidate produced in this workspace.

For submission purposes:

- The current promoted local candidate is `1.08418021`
- It beats the live website leaderboard bar the user is targeting
- It is legal on bytes and timing

## Not Promoted

The later full-cap H200 rerun is not the chosen submission:

- Run folder:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_fullcap_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828`
- Exact result from its final log:
  `legal_ttt_exact val_bpb:1.10122655`

Reason:

- It is materially worse than `1.08418021`

## Relevant Files

- Candidate metadata:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_proxybudget_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828/submission.json`
- Candidate exact log:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_proxybudget_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828/logs/h200_upstream_pr1413_proxybudget_seed42_resume_legal_ttt_only.txt`
- Candidate train log:
  `/home/aryang9/sandbox/parameter-golf/.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_proxybudget_seed42/records/track_10min_16mb/2026-04-06_SP8192_QK5_LegalTTT_1.0828/logs/h200_upstream_pr1413_proxybudget_seed42.txt`

## Next Step

Create a clean submission package from the promoted run, validate that package, then open the PR and submit it unless a new exact local run beats `1.08418021`.
