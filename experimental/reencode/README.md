# Re-encode drift experiments (2026-11-29)

Does error accumulate when decoded data are re-encoded, or upserted into again and again? And
what removes the avoidable moves without changing fresh encodes? Background: ENCODER.md §6 (the
fixed point, upsert's held decisions) and §5.1.1 (the escape shortcut).

Run from this directory with `uv run --project .. python <script> [cases]` (`chain.py`,
`upsert_chain.py`, `toggle.py`, `lattice_walk.py`, which import `common.py`), or from the repo
root with `uv run --project experimental python experimental/reencode/<script>` (`freq.py`,
`reach.py`, `escape_cost.py`, `quarter_outcomes.py`, which use the corpus in `../value`).

| script | question | result |
|---|---|---|
| `chain.py` | plain re-encode chains, 30 rounds | every chain settles within 2 rounds, inside the original bound |
| `upsert_chain.py` | 60 upsert cycles of 1-5 samples; drift in coarsest stored steps | under one step (0.50 noise, 0.75 outliers/walks, 0.96 grids + tolerance); no growth |
| `toggle.py` | add/delete toggles for 200 cycles | nothing accumulates (nested absolute grids) |
| `lattice_walk.py` | can a data-anchored scaled lattice random-walk? | no: off-lattice data falls back to the binary grid, drift < half a step |
| `freq.py` | re-encode moves on the realistic corpus | 0 of 10,680 block encodes |
| `reach.py` | fresh blocks an "already on the finer grid" test would touch | 0 of 1,064 floored corpus blocks |
| `escape_cost.py` | escape shortcut: time and bytes per build | exact shortcut +0.04 us/block, corpus bytes unchanged |
| `quarter_outcomes.py` | how often the shortcut passes a block to the full test | 19% of corpus blocks, 0 of them escaped |

Measured with prototype hooks since removed (env-var knobs in the encoder): widening the old
escape trigger from 0.05 to 0.15 cut re-encode flips 55 -> 5 in 6,000 outlier blocks, and a
noise-floor guard margin of 1.05 instead of 1.02 cut floor flips 3 -> 1 in 20,000. Both only
moved a threshold, so neither shipped: the exact escape shortcut and upsert's held decisions
(power-of-two growth and kept-count rules) replaced them.
