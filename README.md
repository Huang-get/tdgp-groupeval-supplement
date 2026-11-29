# Anonymous supplementary package

This package contains the partition files, prompts, run log, and analysis
scripts used by the paper. It intentionally excludes raw videos/features,
model checkpoints, and API keys.

## Partitions

- `partitions/ek55_manual_19.json`: EK55 manual 19-group partition (125 verb
  ids, 0-based).
- `partitions/ek100_tdgp_18.json`: EK100 TDGP 18-group partition (97 verb
  ids, 0-based).
- `partitions/P1.json` ... `P6.json`: six prompt-driven partitions over the
  119 named EK55 verbs.
- `control_partitions/*.normalized.json`: three runs each for P1 control,
  random, repeat, and shuffle prompts (same LLM, temperature 0).
- `control_partitions/run_log.jsonl`: time/model/temperature for each call.
- `prompts/*.txt`: exact prompt texts.

## Scripts

Run from the package root (or place `scripts/` on `PYTHONPATH`):

- `prompt_partitions.py`: definitions of P1-P6.
- `parse_control_partition.py`: validate a partition (unique coverage, group
  count).
- `eval_control_partitions.py`: ARI/cohesion comparisons in Appendix D.
- `effect_size.py`: Figure 3 / C1 effect sizes, percentile cluster bootstrap,
  and fixed-group-size permutation tests.
- `table5_recheck.py`: Table 5 cohesion column and paired cluster bootstrap.
- `ek100_cohesion_ci.py`: EK100 cohesion and its cluster CI.
- `eval_nosg_group.py`: group top-1 / macro / ECE / AURC from an exported npz.
- `eval_head_agg_blend.py`: helper used by `eval_nosg_group.py`.
- `eval_group_calibration.py`: group calibration/ECE helper.
- `make_fig_semantic.py`: Figure 3.
- `build_ek100_groups_tdgp.py`, `audit_groups_tdgp.py`: EK100 group build and
  C1-C5 audit.

## Minimal commands

```bash
python scripts/parse_control_partition.py control_partitions/p1_1.normalized.json
python scripts/eval_control_partitions.py   --ref control_partitions/p1_1.normalized.json --matrix
python scripts/effect_size.py
python scripts/table5_recheck.py
python scripts/ek100_cohesion_ci.py
```

The scripts read only local JSON/npz files and do not modify data.

## Not included

- EPIC-KITCHENS videos/features (available from the official dataset).
- Model checkpoints and weights.
- `paper/api_key.txt` (never packaged).
- The unified re-export JSON; it will be added after the single-pass
  re-evaluation described in the paper's Appendix F.

## Note on RULSTM

See `notes/RULSTM_reproduction.md`. The raw log/config still need to be
archived; until then the RULSTM row is a reproduction claim, not a
literature-reported value.
