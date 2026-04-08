# H200 PR1413 SP8192 QK5 Legal TTT

Clean submission package for the local `1xH200` PR1413 rescue run.

- Exact `legal_ttt_exact`: `1.08418021`
- Artifact: `final_model.int6.ptz` (`15,968,912` bytes)
- Track: `records/track_10min_16mb`

Compliance:

- Local train time: `4,511,317 ms`
- Local exact eval time: `1,978,188 ms`
- Approved conversion: `600s` on `8xH100` = `4,615,816 ms` on `1xH200`
- Train equivalent: about `586.4s` on `8xH100`
- Eval equivalent: about `257.1s` on `8xH100`

This package is based on the archived local run under:

- `.archive/run-snapshots/parameter-golf-pr1413-run-h200_upstream_pr1413_proxybudget_seed42/.../2026-04-06_SP8192_QK5_LegalTTT_1.0828`

The archived folder is provenance only. This folder is the lean tracked package for PR/submission.
