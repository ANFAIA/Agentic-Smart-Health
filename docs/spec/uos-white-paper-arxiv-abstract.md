# Abstract for the arXiv submission form

**Status:** draft of 1 January 2027, **not approved by the author**. Nothing can be submitted until every red mark of
[`uos-white-paper.tex`](uos-white-paper.tex) is settled: the ones that say `TODO` are the author's, and the ones with
a letter wait for a result.

**Title:** UOS: An Open Format That Puts CBCT and Intraoral Scan in One Scene of 3D Gaussians

**Rules for this field:** plain text, no LaTeX, at most 1,920 characters (this draft: 1,564). The PDF opens with this
same text, so change both together. Every figure here must appear in the paper with the same scope.

**Where the paper gives each figure:** 20 containers, §3.5; no resolution and no saving, §4.3; 24 scans, 12 patients,
0.14 mm and 0.76 mm, §6.2; sixteen evaluations, four, five and seven, Table 4. What may still change: the number of
containers, a sentence about the published registration it is being compared with, and the count of evaluations.

---

A dental case arrives in pieces: an intraoral scan, a cone-beam CT (CBCT), photographs and reports, each in its own format, while the relations between them stay inside the software that computed them. We present UOS (Unified Oral Scene), an open container that keeps those relations and puts the inside of the teeth, measured by the CBCT, and their outside, seen by the scanner, in one scene of 3D Gaussians: small soft ellipsoids that carry a density or a colour. Each layer says whether its values were measured, each alignment carries its residual and who computed it, and what a trained model inferred is kept in a part that can be taken out. The Gaussians add no resolution and, at the voxel size of a CBCT, save no space; what they give is one kind of data to draw, to label by tooth and to switch on and off. We release the specification, a validator, 20 synthetic test containers, a reference implementation and a viewer, and follow one simulated patient from the scan to the container. Everything rests on placing the scan on the CBCT. On 24 simulated scans of 12 patients set aside for the test, aligning by the edge of the crowns leaves them a median of 0.14 mm from their true place and no point beyond 0.76 mm; the error in people has not been measured. Sixteen evaluations, each with its criteria set before the run, cover this and the rest of the pipeline: four passed at the first attempt, five after a correction and seven failed. None of this is clinical validation, and UOS remains a proposal until somebody else writes a program that reads it.
