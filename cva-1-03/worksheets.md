# Worksheets — CVA 1.03 — Multimodal Vision–Language Models

## 4. Code and companion-material note

Code in this part is illustrative and minimal, by design: the full implementation belongs to Part 3, the Coding Session. The single excerpt shown (in segment c05's board extension, never as an unexplained screenshot) is the alignment-scoring idea expressed in teaching pseudocode:

- Encode a batch of images and a batch of texts; normalise every resulting vector to unit length.
- Multiply the image matrix by the transposed text matrix to obtain every pairwise similarity in one table.
- Read the diagonal as the matched pairs and every off-diagonal entry as a non-match to be pushed apart.

Narration for the excerpt, delivered while it is on screen: the first line exists because comparison must be between directions, so normalisation happens before any scoring, never after; the second line is the whole contrastive economy — one matrix product produces the entire table of 1,024 scores for our 32-pair batch, which is why large batches are affordable and why each match faces so many rivals; the third line states the training signal honestly — the diagonal is not a label file supplied from outside, it is the pairing the data arrived with, and if those pairings are noisy or shortcut-ridden, this line teaches that too. The runnable version, with shapes printed at every step, lives in the repo folder for CVA 1.03 and is built live in Part 3.

Exercise note: the assessed exercise for CVA 1.03 lives in Part 4, the Tutorial (for three multimodal briefs, choose alignment-only, captioning or VQA architecture — and name the evaluation that matches each). This Learning Session carries one unassessed check, stated at c10 and repeated in the pinned comment: take one multimodal headline result and list what it does not tell you — the prompt wording, the candidate list, or the ranking depth at which retrieval was measured. Learner answers are not collected or graded in this part.


---

## 4. Worked arithmetic and companion-material note

The complete worked arithmetic, reproduced on the boards in this order and recomputed and verified at pack time (exponentials, sums, shares and logarithms computed independently of the narration draft and matched to three decimal places):

- Similarity table (declared teaching values; rows are photographs, columns are slips): row one 0.80, 0.20, 0.10, 0.00; row two 0.15, 0.75, 0.25, 0.05; row three 0.05, 0.20, 0.70, 0.30; row four 0.00, 0.10, 0.35, 0.65. Diagonal: 0.80, 0.75, 0.70, 0.65 — each the largest in its row.
- Temperature: divide by 0.5, doubling every value. Logits: row one 1.60, 0.40, 0.20, 0.00; row two 0.30, 1.50, 0.50, 0.10; row three 0.10, 0.40, 1.40, 0.60; row four 0.00, 0.20, 0.70, 1.30.
- Row softmaxes (image-to-text): row one exponentials 4.953, 1.492, 1.221, 1.000, sum 8.666, diagonal share 0.572, loss 0.559. Row two: 1.350, 4.482, 1.649, 1.105, sum 8.585, share 0.522, loss 0.650. Row three: 1.105, 1.492, 4.055, 1.822, sum 8.474, share 0.479, loss 0.737. Row four: 1.000, 1.221, 2.014, 3.669, sum 7.904, share 0.464, loss 0.767. Mean row loss: (0.559 + 0.650 + 0.737 + 0.767) / 4 = 2.713 / 4 = 0.678.
- Column softmaxes (text-to-image): column one exponentials 4.953, 1.350, 1.105, 1.000, sum 8.408, share 0.589, loss 0.529. Column two: 1.492, 4.482, 1.492, 1.221, sum 8.687, share 0.516, loss 0.662. Column three: 1.221, 1.649, 4.055, 2.014, sum 8.939, share 0.454, loss 0.790. Column four: 1.000, 1.105, 1.822, 3.669, sum 7.597, share 0.483, loss 0.728. Mean column loss: (0.529 + 0.662 + 0.790 + 0.728) / 4 = 2.709 / 4 = 0.677.
- Symmetric total: (0.678 + 0.677) / 2 = 0.678 to three decimal places.
- Zero-shot trace one: similarities 0.72 (red umbrella), 0.18 (black suitcase), 0.31 (wooden bench); winner red umbrella; margin 0.72 − 0.31 = 0.41. Trace two: 0.66 (torn edge) against 0.68 (intact); winner intact; margin 0.68 − 0.66 = 0.02; the traced photograph is the torn one, so the traced decision is wrong — by design, as the pack's thin-margin teaching case.
- Scale note stated for the repo README: the same computation on Part 1's 32-pair batch has 1,024 similarities, 32 row softmaxes and 32 column softmaxes; nothing in the formula changes — only the table's size, the per-match rival count (31, from Part 1), and the cost of the exponentials.
- Unassessed check (stated at c11): with row one's diagonal at 0.40 instead of 0.80, its logit becomes 0.80, its exponential 2.226, the row sum 2.226 + 1.492 + 1.221 + 1.000 = 5.939, the diagonal share 0.375 (rounded from the unrounded exponentials), and the row loss 0.982 — computed from the unrounded exponentials as 0.9815 and rounded to three places; the earlier 0.981 came from rounding the share first. (Pack author's verified answer, not spoken in the narration; rounding path fixed 2026-12-18, cure 6.)

Exercise note: the assessed exercise for CVA 1.03 lives in Part 4, the Tutorial (for three multimodal briefs, choose alignment-only, captioning or VQA architecture — and name the evaluation that matches each). This Whiteboard session carries the one unassessed check above, stated at c11 and repeated in the pinned comment. Learner answers are not collected or graded in this part.

