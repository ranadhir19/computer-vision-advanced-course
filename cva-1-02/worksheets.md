# Worksheets — CVA 1.02 — Diffusion Models for Vision

## 4. Code and companion-material note

Code in this part is illustrative and minimal, by design: the full implementation belongs to Part 3, the Coding Session. The single excerpt shown (in segment c03's board extension, never as an unexplained screenshot) is the forward-noising idea expressed in teaching pseudocode:

- Take the clean image and a step number from the fixed schedule.
- Look up the schedule's two precomputed mixture weights for that step.
- Return the weighted sum of the clean image and fresh Gaussian noise of the same shape.

Narration for the excerpt, delivered while it is on screen: the first line exists because the forward process is a contract, not a model — the image and the step are inputs, never learned; the second line is the whole point of designing the destruction in advance, because precomputed weights mean any noise level can be produced in one jump, which is what makes training efficient; the third line states the mixture honestly — every noisy image in this course is part photograph, part noise, in proportions we chose and can state. The runnable version, with shapes printed at every step, lives in the repo folder for CVA 1.02 and is built live in Part 3.

Exercise note: the assessed exercise for CVA 1.02 lives in Part 4, the Tutorial (given a generation brief, specify conditioning, guidance and the audit battery to run before release). This Learning Session carries one unassessed check, stated at c11 and repeated in the pinned comment: take one generated image you have admired and name which of the three audits — variety, fidelity, memorisation — it tells you nothing about, and why. Learner answers are not collected or graded in this part.


---

## 4. Worked arithmetic and companion-material note

The complete worked arithmetic, reproduced on the boards in this order and checked twice at pack time:

- Latent state: 4 times 64 times 64 equals 16,384 values. Pixel-space partner (from Part 1): 512 times 512 times 3 equals 786,432 values.
- Brief conditioning: 16 tokens times 256 values per token equals 4,096 conditioning values. Step embedding: one vector of length 256.
- Cross-attention, one head: latent positions 64 times 64 equals 4,096 queries; each scored against 16 brief tokens; score entries 4,096 times 16 equals 65,536.
- Guidance combination at the named cell: unconditioned prediction 0.20; conditioned prediction 0.60; brief's difference 0.60 minus 0.20 equals 0.40; weight 4; guided prediction 0.20 plus 4 times 0.40 equals 0.20 plus 1.60 equals 1.80.
- Update at the named cell (declared teaching coefficients: removal coefficient 0.25, noise coefficient 0.50, drawn noise value minus 0.10): removal term 0.25 times 1.80 equals 0.45; noise term 0.50 times minus 0.10 equals minus 0.05; next value 2.40 minus 0.45 minus 0.05 equals 1.90.
- Step and walk cost: predictions per pass 16,384; per guided step 2 times 16,384 equals 32,768; per 50-step walk 32,768 times 50 equals 1,638,400. Pixel-space walk: 2 times 786,432 times 50 equals 78,643,200. Ratio: 78,643,200 divided by 1,638,400 equals exactly 48.
- Decode: spatial factor 8 per side; 64 times 8 equals 512; output 3 times 512 times 512 equals 786,432 values, matching the pixel-space partner exactly, as it must.
- Generalisation stated for the repo README: the per-walk prediction count is steps times passes times values per grid, so it scales linearly in each factor — halving the step count halves the walk's prediction count, and moving the walk to a space with R times fewer values divides it by R. Guidance always costs its second pass: an unguided walk on the board's numbers would compute 819,200 predictions, exactly half the guided count.

Exercise note: the assessed exercise for CVA 1.02 lives in Part 4, the Tutorial (given a generation brief, specify conditioning, guidance and the audit battery to run before release). This Whiteboard session carries one unassessed check, stated at c11 and repeated in the pinned comment: recount the walk cost from the three starting facts alone (16,384 values, two passes, 50 steps), then state the guidance weight at which the board's cell would have produced a guided prediction of exactly 1.00. Learner answers are not collected or graded in this part. (Pack author's check, not spoken: 0.20 plus w times 0.40 equals 1.00 gives w times 0.40 equals 0.80, so w equals 2.)

