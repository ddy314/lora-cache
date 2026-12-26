# Does the answer limit explain the SQL result?

The original 7B SQL reader ends fewer answers within 96 tokens than direct reuse does. Raw reuse also fixes more of its wrong answers. For this follow-up we let each reader generate up to 256 tokens and grade the same generation both at 96 tokens and at its end. This document specifies how to compare the two limits while collection is in progress, after the original 96-token results and before inspecting the paired execution scores. The first-token distribution comparisons in the progress logs do not enter the calculation.

Use the same 512 Spider questions for each public SQL specialist. Use the native reader, raw history and frames with the four other adapters as rotating writers. Also evaluate the unadapted base from scratch. Run the local execution grader at each limit. Retain all outputs, including runs that fail to terminate.

For each expert, measure the execution gap (frames minus raw) at each limit. The effect of allowing longer answers on this gap is the 256-token gap minus the 96-token gap, paired within each question. A positive value favors frames more at the longer limit. Report counts of newly correct and newly incorrect answers separately for each method. The net difference of these counts between frames and raw must equal the change in the execution gap times 512.

Split the comparison by whether the replay reader reached its end token by position 96. This split uses the same native output for both transfers. It describes the location of the changes. Replay termination is an outcome of the reader and cannot route an unseen request without doing the replay.

Give paired percentile intervals from 10,000 draws over questions and, as a sensitivity analysis, over databases, retaining the pair of budgets, both methods and the original order within a question. Report each specialist separately. Keep this three-condition experiment separate from the ten-condition main run. Changing the batch can affect bfloat16 outputs even before position 96.
