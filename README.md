# Parameter Golf Workspace

Local workspace for packaging and submitting the current leaderboard-targeted H200 run.

Current tracked submission package:

- `records/track_10min_16mb/2026-04-08_H200_PR1413_SP8192_QK5_LegalTTT_1.0842`
- exact `legal_ttt_exact`: `1.08418021`
- artifact bytes: `15,968,912`
- total package bytes: `15,987,393`

Approved timing conversion:

- original challenge budget: `600s` on `8xH100`
- equivalent local budget: `4,615,816 ms` on `1xH200`
- this package: `4,511,317 ms` train, `1,978,188 ms` exact eval

The archived run under `.archive/run-snapshots/.../2026-04-06_SP8192_QK5_LegalTTT_1.0828` is provenance. The tracked package under `records/track_10min_16mb/...` is the folder to validate and submit.

Useful files:

- `SUBMISSION_STATUS.md`
- `records/README.md`
- `scripts/README.md`
- `validate_submission.py`
