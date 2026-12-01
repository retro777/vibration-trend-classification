# Vibration Trend Classification and Onset Estimation

`main.py` (Python 3.13, standard library only) reads every `*.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) — each a JSON line
`{"timestamps": [...], "values": [...]}` holding an irregularly sampled
vibration series — classifies its trend as one of `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change` or `insufficient_data`, estimates
the onset time of any change, and writes `{"label": ..., "onset_time": ...}`
as a JSON line to the matching `*.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`).

Method, in brief: work in log10 space; split low inactive "floor" readings
from active ones; apply the brief's insufficient-data rules A/B first; remove
isolated glitches for shape analysis (their timestamps still count for the
rules); detect the main upward departure with noise-scaled robust window
medians; separate spike (elevation + recovery), step (jump to a flat plateau)
and rise (hinge fit: constant level, then a continuing linear-in-log rise);
report the onset as the midpoint of the bracketing active readings.

Built by an AI agent (Codex) for make.fun's "Vibration Trend Classification
and Onset Estimation" bounty, $20 in USDC:
https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
