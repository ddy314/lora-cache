# Choosing ranks for a resident LoRA

This follow-up was specified after the 6,144 common handoffs and 0.5B prefix interventions, before fitting or evaluating the budgeted maps. The question arose from the compiler. On Qwen2.5 7B the original rank is 16, but giving every KV head eight directions can raise the output projection to rank 240. Can a reader retain most of the improvement with a much smaller adapter?

## Choice and comparison

Use the established 0.5B and 7B maps' calibration data and hyperparameters without new model evaluations. For each expert separately, fit the same residuals with ranks from zero through eight. Rank zero keeps the intercept. The cost in each layer is K extra value directions and g K extra output directions if K is the sum across KV heads and g is the number of query heads per KV head. Give every layer a ceiling R on the total rank of either projection, including its original LoRA.

The deployment case uses R = 64. Also measure R = 32 and 128. In each layer independently maximize the regularized calibration improvement over this finite list, using an exact integer dynamic program. For a radial scale t after applying the norm cap, the gain over an intercept alone is (2t - t^2) times the sum of the first k squared singular values of the whitened cross moment. The control splits the same available directions as evenly as possible. Rotate any surplus starting at the layer index modulo the KV head count. Limit every head to eight directions. Neither allocation has access to test labels, test reads, another expert's maps, or a list of likely recipients.

## Evaluation

For the two endpoint banks, use the same 128 prompts per task, identical recorded continuations and grouping as the prefix interventions. Include raw reuse and the uniform eight-direction method in the same measurement. Report full-vocabulary KL, the proportion of the reduction relative to raw reuse retained by each budgeted fit, and the difference from the even allocation. Preserve both signs of this comparison. The comparison concerns the chosen calibration criterion, whose optimizer need not minimize output KL.

For the ceiling of 64 compile the first three adapters of each bank, reload the standard PEFT checkpoints, and compare with the explicit maps on the eight fixed development sequences from the compilation check. Record the actual ranks, bytes, and discrepancy over the 64 reads. Test the compact 7B tool and reading adapters in the delayed-question setting on the same 64 documents. Use the established 16-step PEFT protocol. Include replay, raw and the original compilation in the same run and grade all paths. Report first-token fidelity and full output agreement separately from file size and time. These are paired follow-ups on the same examples, outside the primary comparison.
