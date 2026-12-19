# Worksheets — CVA 1.04 — Open-Vocabulary Detection and Segmentation

## 4. Code and companion-material note

Code in this part is illustrative and minimal, by design: the full implementation belongs to Part 3, the Coding Session. The single excerpt shown (in segment c04's board extension, never as an unexplained screenshot) is the open-vocabulary scoring idea expressed in teaching pseudocode:

- Encode every written prompt phrase once with the text encoder and normalise each phrase vector to unit length.
- For each proposed region, encode its visual features and normalise the region vector to unit length.
- Score the region against every phrase by direction, record the winning phrase, its score and the runner-up margin, then apply the stated threshold and margin rule before any name is issued.

Narration for the excerpt, delivered while it is on screen: the first line exists because phrases are the new classification rows, written rather than trained, so their wording is part of the model and is versioned like one; the second line keeps comparison honest in the shared space — direction, not vector length, as CVA 1.03 established; the third line is the whole topic in one instruction — a name is issued only after the winning score and its margin survive a rule stated in advance, and everything below that rule leaves unnamed, toward the abstention path, never toward the nearest label. The runnable version, with shapes printed at every step, lives in the repo folder for CVA 1.04 and is built live in Part 3.

Exercise note: the assessed exercise for CVA 1.04 lives in Part 4, the Tutorial (specify the rejection policy for a stated deployment — the false-accept budget, the abstention path, and the metric that proves the budget is met). This Learning Session carries one unassessed check, stated at c11 and repeated in the pinned comment: take one open-vocabulary headline result and write down what it does not report — the prompt list, the threshold, or the false-accept count on objects no prompt covered. Learner answers are not collected or graded in this part.


---

## 4. Worked arithmetic and companion-material note

The complete worked arithmetic, reproduced on the boards in this order and recomputed and verified at pack time (winners, runner-ups, margins, row sums and budget all computed independently of the narration draft and matched exactly):

- Score table (declared teaching values; rows are regions, columns are prompts in the order life jacket, helmet, rope coil, folded paraglider, fire extinguisher): row one 0.78, 0.15, 0.20, 0.28, 0.12; row two 0.14, 0.81, 0.10, 0.19, 0.22; row three 0.18, 0.12, 0.76, 0.25, 0.09; row four 0.62, 0.18, 0.24, 0.71, 0.33; row five 0.20, 0.26, 0.11, 0.30, 0.74; row six 0.48, 0.31, 0.22, 0.44, 0.39. Total scores: 6 regions times 5 prompts equals 30.
- Decision rule (declared teaching rule): name the winner only when the winning score is at least 0.55 AND the margin over the runner-up is at least 0.05; otherwise refuse the region toward the abstention path.
- Per-region decisions: row one winner 0.78, runner-up 0.28, margin 0.50 — named life jacket. Row two winner 0.81, runner-up 0.22, margin 0.59 — named helmet. Row three winner 0.76, runner-up 0.25, margin 0.51 — named rope coil. Row four winner 0.71, runner-up 0.62, margin 0.09 — named folded paraglider (thinnest passing margin on the board). Row five winner 0.74, runner-up 0.30, margin 0.44 — named fire extinguisher. Row six winner 0.48, runner-up 0.44, margin 0.04 — refused: 0.48 is below the 0.55 threshold and 0.04 is below the 0.05 margin, so it fails both parts independently. Finished board: five names, one refusal.
- Segmentation step: the named paraglider region's box prompts the segmenter; candidate masks at three extents carry declared teaching quality scores 0.88 (canopy alone), 0.71 (canopy with straps) and 0.52 (canopy with wall shadow); the highest-scoring candidate, 0.88, is taken. The segmenter contributes the boundary only — no name, no rejection decision.
- Budget: 200 unknown regions at two false accepts in every hundred allows at most 200 times 2 divided by 100, which is exactly 4 false accepts (Part 1's budget, recomputed).
- Audit table (declared teaching audit counts, in the positions Part 3's measured audit will occupy; every row sums to 200 on each population): threshold 0.40 alone — known 186 named and 14 refused, unknown 58 falsely named and 142 refused, budget broken. Threshold 0.55 alone — known 172 named and 28 refused, unknown 17 falsely named and 183 refused, budget broken. Threshold 0.55 with margin 0.05 — known 165 named and 35 refused, unknown exactly 4 falsely named and 196 refused, budget met exactly; the cheapest row meeting the budget. Threshold 0.70 alone — known 138 named and 62 refused, unknown 2 falsely named and 198 refused, budget met at the highest known-refusal price.
- Unassessed check (stated at c11): winning score 0.58, runner-up 0.55, margin 0.58 minus 0.55 equals 0.03. The threshold part passes (0.58 reaches 0.55) but the margin part fails (0.03 is below 0.05), so the region is refused and routed to the abstention path. (Pack author's verified answer, not spoken in the narration.)

Exercise note: the assessed exercise for CVA 1.04 lives in Part 4, the Tutorial (specify the rejection policy for a stated deployment — the false-accept budget, the abstention path, and the metric that proves the budget is met). This Whiteboard session carries the one unassessed check above, stated at c11 and repeated in the pinned comment. Learner answers are not collected or graded in this part.

