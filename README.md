# onset-sense

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) [![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kacky000/onset-sense/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) [![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/kacky000/onset-sense/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

An entry to [make.fun](https://make.fun)'s bounty *Vibration Trend Classification and Onset Estimation*.

`main.py` reads each vibration series in `$MAKEFUN_INPUT_DIR` and writes a label (`sustained_rise`, `step_stable`,
`spike_recovery`, `no_change` or `insufficient_data`) and an onset time to `$MAKEFUN_OUTPUT_DIR`.

How it decides:

1. Low floor readings of inactive periods are split off with a two-cluster cut of the log amplitudes.
2. Isolated glitches (far from both neighbours) and decaying bursts just after a restart are dropped.
3. The insufficient-data rules count active readings and their time span.
4. A smoothed log series is compared with the level just before its peak run: a run that falls back is a spike, one
   that holds is a step, and one whose last third still sits above its middle third is a sustained rise.
5. Onset: the start of the best two-level split, walked back over a ramp, for steps; a flat-then-linear knee fit for
   rises; the first elevated reading for spikes.

Run: `MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py` (Python 3.13, standard library only).

MIT licence.
