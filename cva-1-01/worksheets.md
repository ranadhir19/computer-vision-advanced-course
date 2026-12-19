# Worksheets — CVA 1.01 — The Vision-Transformer Family in Depth

## 4. Code and companion-material note

Code in this part is illustrative and minimal, by design: the full implementations belong to Part 3, the Coding Session. The single excerpt shown (in segment c03's board extension, never as an unexplained screenshot) is the patch-embedding idea expressed in teaching pseudocode:

- Split the image into non-overlapping square patches of a stated size.
- Flatten each patch and project it with one learned linear map into the token dimension.
- Prepend one learnable classification token and add one learned position vector per position.

Narration for the excerpt, delivered while it is on screen: the first line decides what the model can ever see as one unit, so patch size is a resolution-versus-cost decision, not a detail; the second line is the only place raw pixels enter the model, which is why the projection's size sets so much of the budget; the third line exists because attention on its own does not know where a patch came from — position is added information, not built-in knowledge. The runnable version, with shapes printed at every step, lives in the repo folder for CVA 1.01 and is built live in Part 3.

Exercise note: the assessed exercise for CVA 1.01 lives in Part 4, the Tutorial (given a resolution, dataset size and latency brief, choose the family member and defend it; paper lens on the original vision-transformer paper, read for its scaling claim). This Learning Session carries one unassessed check, stated at c11 and repeated in the pinned comment: name one brief from your own work where the convolutional prior still wins, and the condition that decides it. Learner answers are not collected or graded in this part.


---

## 4. Worked arithmetic and companion-material note

The complete worked arithmetic, reproduced on the boards in this order and checked twice at pack time:

- Toy grid: 8 times 8 equals 64 tokens; feature length 64; one head.
- Global scores: 64 times 64 equals 4,096 entries.
- Windows: window side 4 tokens, so 16 tokens per window; windows per side: 8 divided by 4 equals 2; total windows: 2 times 2 equals 4. Per-window scores: 16 times 16 equals 256. Total windowed scores: 4 times 256 equals 1,024. Ratio: 1,024 is one quarter of 4,096.
- Shift: offset two tokens (half a window) in each direction; window size and score count unchanged (1,024); cross-border reach extends by one half-window step per shifted layer.
- Merge: groups of 2 by 2 tokens merge, so the grid side halves (8 to 4), the token count quarters (64 to 16), and the concatenated feature length doubles (64 to 128) before projection. Global scores over the merged grid: 16 times 16 equals 256.
- Realistic scale: 224 divided by 16 equals 14, so the grid is 14 by 14 and the token count is 196. Global scores: 196 times 196 equals 38,416. Windows of 7 by 7 hold 49 tokens; windows per side: 14 divided by 7 equals 2; total windows 4. Per-window scores: 49 times 49 equals 2,401. Total: 4 times 2,401 equals 9,604, one quarter of 38,416.
- Generalisation stated for the repo README: with N tokens, window size M tokens per window and token count large compared with the window, global score entries grow as N squared while windowed entries grow as N times M — the window's cost per token is fixed, so total windowed cost grows linearly in N. Multi-head counts multiply both designs by the same head count and do not change the comparison.

Exercise note: the assessed exercise for CVA 1.01 lives in Part 4, the Tutorial (given a resolution, dataset size and latency brief, choose the family member and defend it; paper lens on the original vision-transformer paper, read for its scaling claim). This Whiteboard session carries one unassessed check, stated at c11 and repeated in the pinned comment: recount the realistic-scale row (196 tokens, windows of 49) from the two starting facts alone, and name the input resolution at which the global count first exceeds one million entries. Learner answers are not collected or graded in this part. (Pack author's check, not spoken: the global count exceeds one million when the token count first exceeds 1,000, since 1,000 squared is exactly one million and 1,001 squared is 1,002,001.)

