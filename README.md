# Parameter Golf Workspace

This repository is Aryan Gupta's working Parameter Golf repo: experiment staging, H200 development, and submission prep around an organizer-approved `1xH200` equivalence path.

It is not a mirror of the public challenge repository. The goal here is to keep one fast-moving, reproducible workspace centered on the current best lane and the shortest path to an accepted record.

## Current Status

- Primary objective: finish a valid `10min_16mb` record attempt under the organizer-approved `1xH200` equivalence path, not just a good local score.
- Development hardware: `1xH200 NVL`.
- Submission hardware: `1xH200 NVL` under the empirical equivalence cap.
- Reference challenge hardware: `8xH100 SXM`.
- Current confirmed official leaderboard best: `1.11473509` from merged PR `#1019` (`AR Self-Gen GPTQ + XSA-all + BigramHash 3072x112`).
- Current recovered lane: `records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback/`.
- Best local recovered result so far:
  - `final_int6_sliding_window_exact = 1.11623907`
  - `legal_ttt_exact = 1.11382777`
  - `bytes = 15,860,692`
- Dev-side train proxy limit on `1xH200 NVL` for the `8xH100` 10-minute cap:
  - target `<= 7,185` steps
  - target `<= 4,615,816 ms` (`~76.9 min`)
- Practical acceptance gate against the current public leader:
  - exact promoted run on `1xH200 NVL` must clear bytes and the `4,615,816 ms` proxy train cap
  - submission metric must clear the confirmed official bar by `0.005` nats, so target `<= 1.1118`
  - unless organizers say otherwise, keep the remaining challenge expectations unchanged, including evaluation legality and significance evidence for a new SOTA claim

## Current Direction

- The under-budget `7185`-step artifact (`final_model_h100proxy7185_seed1337.*`) is no longer the main winner path. Full-val eval-side smoke put its n-gram score at `1.7132`, so treat that lane as effectively dead for record purposes.
- Public PR `#755` is no longer a clean default lane here. Its gravity-tokenizer path is under tokenizer-correctness scrutiny in the upstream thread, so treat it as blocked until we either correct the tokenizer itself or the public issue is resolved cleanly.
- Public `1.080x` n-gram-tilt claims are not clean submission gates right now. PR `#1420` is under causality scrutiny, and PR `#1437` explicitly reclassifies its corrected `1.08091` run as a diagnostic, not a record claim.
- The best clean public open anchor we currently trust is PR `#1413` at `1.08279384`, but this sandbox does not currently have the `sp8192` dataset/tokenizer assets needed to run that family locally.
- PR `#1445` at `1.0889` is the strongest newly active budget-legal practical alternative we have found so far. It is weaker than PR `#1413`, but it ships a self-contained `train_gpt.py`, uses standard score-only eval, and only needs `sp4096` data, which makes it a useful local staging lane while `sp8192` finishes.
- The strongest runnable local fallback remains merged PR `#1019` until either `sp4096` or `sp8192` data exists here.
- The repo now includes prefix-data paths for both new tokenizer families:
  - [scripts/setup_sp8192_prefix_data.sh](/home/aryang9/sandbox/parameter-golf/scripts/setup_sp8192_prefix_data.sh) for the clean PR `#1413` family.
  - [scripts/setup_sp4096_prefix_data.sh](/home/aryang9/sandbox/parameter-golf/scripts/setup_sp4096_prefix_data.sh) for the practical PR `#1445` family.
- Both setup helpers now accept an optional `REUSE_SP_MODEL_PATH=/path/to/fineweb_<vocab>_bpe.model` override, which lets us skip local SentencePiece training when we already have a trusted upstream tokenizer model on disk.
- The H200 watcher no longer treats a tokenizer family as ready just because the symlink exists; it now checks `data/manifest_sp*.json` and requires the intended train-shard count (`80` for `sp8192`, `143` for `sp4096`) before it will auto-launch that lane.
- The H200 launch defaults for the new public lanes now use stack-specific `8xH100 -> 1xH200` time math rather than the generic ceiling:
  - PR `#1413`: upstream seed-42 log is `5082` steps in `588015 ms` on `8xH100`, so the local default is `5082` steps and `4523s` on `1xH200`.
  - PR `#1445`: upstream seed-42 log is `5102` steps in `590087 ms` on `8xH100`, so the local default is `5102` steps and `4539s` on `1xH200`.

## Recommended Workflow

If you are picking work back up, use this order:

```bash
python scripts/record_push_status.py --seed 1337
bash scripts/icrn_h200_record_push.sh artifact
bash scripts/icrn_h200_record_push.sh proxy
bash scripts/icrn_h200_record_push.sh combined
bash scripts/icrn_h200_record_push.sh report
```

Use `record_push_status.py` to see the current promoted winner from the H200 search state and the remaining optional `8xH100` cross-check commands.

For H200 training experiments, treat the proxy budget as a hard dev-side guardrail. The launchers now default to that proxy cap and refuse longer unconstrained train runs unless you explicitly set `ALLOW_OUT_OF_BUDGET_DEV_RUN=1`.

## Repo Map

- `README.md`: this file, focused on the current operating flow.
- `JOURNAL.md`: chronological experiment log and decision history.
- `PLAN.md`: older execution plan; useful for context, not the live source of truth.
- `RUNPOD_READY.md`: older `8xH100` launch checklist and handoff notes.
- `records/`: submission-shaped folders and recovery copies.
- `records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback/`: current recovered record lane.
- `scripts/`: launchers, evaluators, packaging helpers, and orchestration.
- `scripts/README.md`: categorized script index.
- `runpod/`: pod sync, launch, watch, and fetch helpers.
- `configs/`: environment and launch config files.
- `candidates/`: older lane snapshots and side paths.
- `data/`: cached dataset and tokenizer assets.

## Current Record Lane

The repo is currently organized around the recovered March 23 public stack plus local H200 continuation work:

- Base stack: LeakyReLU squared MLP, parameter banking, parallel Muon, GPTQ-lite int6, legal score-first TTT.
- Main record-prep folder:
  [`records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback`](records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback)
- Current orchestration entrypoint:
  [`scripts/icrn_h200_record_push.sh`](scripts/icrn_h200_record_push.sh)
- Current search-state reporter:
  [`scripts/record_push_status.py`](scripts/record_push_status.py)

The older VRL/export lane is still in the repo for reference, but it is parked unless the active lane fails bytes, legality, or the organizer-approved H200-equivalent timing gate.

## High-Value Commands

Check the ranked H200 search state:

```bash
python scripts/record_push_status.py --seed 1337
```

Run the full H200-first search sequence:

```bash
bash scripts/icrn_h200_record_push.sh all
```

Run only the cheap artifact-only TTT sweep:

```bash
bash scripts/icrn_h200_record_push.sh artifact
```

Run only the H100-step proxy sweep:

```bash
bash scripts/icrn_h200_record_push.sh proxy
```

Run a single constraint-fitting H200 training proxy:

```bash
bash scripts/icrn_h200_ttt_h100_proxy.sh
```

Build the `sp8192` prefix data needed for the clean PR `#1413` family:

```bash
bash scripts/setup_sp8192_prefix_data.sh
```

Build the `sp4096` prefix data needed for PR `#1445`:

```bash
bash scripts/setup_sp4096_prefix_data.sh
```

Launch the clean PR `#1413` H200 proxy-budget baseline once `sp8192` data exists:

```bash
bash scripts/icrn_h200_upstream_pr1413_proxybudget.sh
```

Launch the PR `#1445` H200 proxy-budget baseline once `sp4096` data exists:

```bash
bash scripts/icrn_h200_upstream_pr1445_proxybudget.sh
```

Leave a watcher running that auto-launches the next H200 baseline once the GPU is actually free:

```bash
bash scripts/watch_h200_and_launch_next.sh
```

Launch the promoted exact `8xH100` seed-1337 candidate for an optional cross-check:

```bash
ARCH_CANDIDATE=baseline TTT_CANDIDATE=baseline SEED=1337 \
bash scripts/h100_record_push_candidate.sh
```

Package merged metadata from a train log plus resumed legal-TTT log:

```bash
python scripts/prepare_submission_metadata.py LOG_A LOG_B
```

## Conventions

- Keep the repo runnable without reconstructing context from Discord or PR threads.
- Treat `JOURNAL.md` as the experiment ledger.
- Prefer adding submission-shaped outputs under `records/` rather than scattering results.
- Use `scripts/record_push_status.py` as the source of truth for promotion decisions.
- Keep H200 training tests inside the proxy budget unless an unconstrained run is explicitly intentional.
- Avoid reopening parked lanes unless the active lane fails on bytes, eval legality, or the H200-equivalent timing gate.

## Related Docs

- [`RUNPOD_READY.md`](RUNPOD_READY.md)
- [`JOURNAL.md`](JOURNAL.md)
- [`scripts/README.md`](scripts/README.md)
- [`records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback/README.md`](records/track_non_record_16mb/2026-03-24_H200_LeakyReLU_LegalTTT_FlashFallback/README.md)
