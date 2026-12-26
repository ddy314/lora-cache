# What happens after a rejected tool call?

**Measurements in this release.** Both models completed the first 256 questions. The extra 512 and crossed transcripts cover 0.5B only. The planned confirmatory 7B test below was not run. The 7B observation is exploratory.

## Original design

## Motivation

On the 256 two-lookup questions the public 7B tool expert made 152 first requests that the exact-title interface rejected. The first request and reply precede any treatment. Among these 152, direct reuse obtained a supporting page on the second call once, compared with 28 times for frames. The end-to-end answer F1 also rose, although the total number of questions with both supporting pages was the same. This observation motivated the following test. It was made after analyzing the original questions, independently of the one-switch study.

## New questions and endpoint

Use the existing ten-title HotpotQA sampler with its original seed 3358 and exclusions. Skip the first 1,024 eligible examples, including the 256 already reported and the following development region. Use the next 512 without replacement. Keep the original page service, role assignments, turn boundaries, 48-token calls, 32-token answer cap, exact title parser, adapter maps and decoding. Use both endpoint banks with no further fitting.

The main comparison in this follow-up is on 7B. Among questions for which the common first request is rejected, how often does the second request obtain an annotated supporting page? Compare frames minus raw reuse. Report counts, a paired percentile interval with 10,000 draws on questions within this stratum, and the two-sided exact conditional binomial test on the discordant pairs. Show the unadapted transfer by full reader replay, all first-call outcomes, and the corresponding 0.5B results. Do not combine the two question sets in this test.

Also report accepted second requests, both supporting titles retrieved, exact answers and F1 over all questions, and by first-call validity. Retain malformed calls, duplicates and capped outputs in the denominators. The second-choice agreement score counts two invalid calls as a match. Count the reasons a request fails. Rejection by this local interface makes no assertion about whether an answer is in general well-formed or useful.

## Separate choices from reading

On the new questions record the two freely generated second calls under raw reuse and value frames. Compute the four combinations of second-call transcript and cache method. A transcript includes the exact generated token sequence and the corresponding service response. To change the cache while keeping that transcript fixed, feed the chosen call token by token under the other method, followed by its actual tool response. Let the final expert generate its own answer. Use the same initial request and the same experts throughout. Check that forcing the original call back through its own path reproduces the stored history or generated answer.

Let f(c,r) denote F1 with second-call transcript c represented and read under r. Index raw reuse by 0 and frames by 1. Report the mean transcript contrast, the average of f(1,r) minus f(0,r) over r. Report the mean representation contrast, the average of f(c,1) minus f(c,0) over c. These add to the end-to-end difference for every question. Report the two controlled contrasts separately as well. This decomposition is symmetric and does not require an additive model.

Finally replay both live trajectories with the second service reply replaced by the same neutral message, “No page text is available.” Keep the generated second request, first reply and final question. Measure whether the difference between the live trajectories survives when that reply carries no information. The intervention changes both content and length. All these secondary comparisons use paired intervals over the same questions. They are exploratory and do not redefine the endpoint.
