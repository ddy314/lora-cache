# Does an old handoff or the current read explain the change?

**Measurements in this release.** We ran the two live schedules on both models. The additional crossed trajectories described below cover 0.5B only.

## Original design

The two opening-writer schedules give a puzzle. On 0.5B, frames bring the attention outputs at fixed replay states closer to their targets even when the opening writer returns, but the live decoder KL increases on those turns. A reset control replaces past rows with each writer's fresh replay and changes the context that created them. A different question is what happens if every past row still comes from a real handoff trajectory.

## Fixed comparison

Use the original 0.5B and 7B banks, both CoQA and multi-turn BFCL, all 96 conversations, the two recorded schedules and their original batches. Keep every token, writer, block boundary, scored site, mask and reference distribution. No new training or tuning. This is a follow-up after seeing the ownership and repeated-transfer experiments. Do not include these measurements in the single-switch headline.

At each turn, let the past come from the live raw or live frame trajectory. Within each history compare two possible ways to process the current block. The raw read takes the actual past keys and original producer values. The frame read takes those keys and the same values encoded in the corresponding producer's frame. In particular, record the pre-encoding values of the frame trajectory directly, avoiding an additional inverse and round of quantization. Crossed reads end at that turn and never change either live trajectory. Both live diagonals must reproduce the original scores. The initial transfer has identical underlying histories and therefore zero history contribution.

Write `L(r,h)` for the recorded-path KL of read rule `r` after history `h`, with `R` for raw and `F` for frames. Split the live reduction `L(R,R) - L(F,F)` into

- Current read, one half of `[L(R,R) - L(F,R)] + [L(R,F) - L(F,F)]`.
- History, one half of `[L(R,R) - L(R,F)] + [L(F,R) - L(F,F)]`.

The two differences average the two possible orders of changing one factor at a time. Also retain both individual differences. For each model and corpus report the two contributions separately on inherited and own opening blocks and their paired interactions. Match the same eligible turns from the original role analysis. Give each conversation equal weight. Resample 96 conversations with replacement 10,000 times, retaining both schedules and every turn within each draw. The signs and intervals are descriptive for these fixed banks. Crossed reads require extra storage and are used only for this diagnosis.
