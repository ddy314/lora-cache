# What rank should a directed transfer get?

**Measurements in this release.** We ran the capped rank-eight, dense and token regressions on both models. The extra radius and rank-sixteen comparisons below cover 0.5B only.

## Original design

This comparison follows the rank-eight and dense pair fits. On the 384 prescribed continuations, those two controls bracket or nearly match the errors of the shared frames. A rank-eight change for **each** endpoint does not imply a rank-eight change between them. A transfer from expert a to b uses the matrix `inverse(M_a) M_b`. Its difference from the identity has rank at most sixteen. The radius bound on the two factors need not hold for the relative map.

Reuse the original directed readout moments for 0.5B and 7B. Fit each tested direction at ranks eight and sixteen, both with the original 0.65 radius and with no radius. Use the original regularizer and intercept. Keep the dense control without a radius. Require the repeated controls to reproduce the original prescribed-continuation results. These maps need only operate in one direction and have access to both endpoints at calibration time.

On each endpoint bank evaluate the same 128 prompts per task with the same batch geometry as the original interventions. Average KL equally over prompts. Report each directed fit minus frames and a paired 95% interval from 10,000 draws within tasks. These secondary comparisons describe the price of sharing. An interval spanning zero does not demonstrate equivalence. The term rank here refers to the residual from identity, separate from the rank of an exported LoRA factor or the width of the cache.
