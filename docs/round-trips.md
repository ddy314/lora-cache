# What happens on the return trip?

One switch leaves open an important question. A direct regression can have access to more information than a shared frame. When the next expert leaves, the mapped history may become input to another regression. The maps need not undo one another.

We designed this follow-up after observing the 0.5B single-switch and first-writer controls. It uses the two original writer schedules on both backbones, identical transcripts and identical probe positions. These are repeated measurements on the same conversations. No thresholds or new test subsets are selected.

## Interventions

1. Chain the directed rank-eight maps. At a switch rewrite the full cache from the last active expert into the new expert, then write the new block natively.
2. Chain the dense directed maps by the same procedure.
3. Give each directed map an archive. Keep every block in its original writer's coordinates. At each switch use the writer identity to transform each block once into the recipient's coordinates. Use the identity for the reader's own blocks. New rows are computed from this view. Do this for both the rank-eight and the dense map.
4. Chain the relative maps implied by the frames, materializing them into the previous cache at every handoff. This control has the same cycle law in real arithmetic as the shared representation, and rounds each rewritten value back to bfloat16.
5. Compare with raw reuse and the unmodified shared cache from the original role intervention. Recompute the raw path to check alignment.

All maps act only on values. Keys are retained. For 7B fit the missing two directions into the second tool expert, using the same calibration data and procedure. The archive controls keep the actual blocks produced during their own live computation. They have no access to replayed hidden states.

## Measurements

Report the first read, later reads of someone else's initial block, and returns to one's own initial block separately. For each conversation average over all eligible turns in both schedules. Compare against replay with full-vocabulary KL on the recorded path. Use paired intervals over whole conversations. Also measure the relative squared error of the initial value tensor on each return, excluding padding. This separates distortion of previously written rows from upstream changes to the newly written ones. An archive that uses the identity on return preserves the initial tensor exactly.

The ordered regressions are controls for the choice of representation. They use one corresponding head per layer and the same unlabeled calibration material throughout. No conclusions about the speed of a particular third-party serving system follow from them.
