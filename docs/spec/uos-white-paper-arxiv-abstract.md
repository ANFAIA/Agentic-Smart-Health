# Abstract for the arXiv submission form

**Status:** draft of 1 January 2027, **not approved by the author**. Nothing can be submitted until every red mark of
[`uos-white-paper.tex`](uos-white-paper.tex) is settled. They are all decisions of the author.

**Title:** UOS: An Open Format That Puts CBCT and Intraoral Scan in One Scene of 3D Gaussians

**Rules for this field:** plain text, no LaTeX, at most 1,920 characters (this draft: 1,808). The PDF opens with this
same text, so change both together. Every figure here must appear in the paper with the same scope.

**Where the paper gives each figure:** 42 containers, §3.5; no resolution and no saving, §4.3; 24 scans, 12 patients,
0.14 mm, 0.76 mm and how other methods do, §6.2; nineteen evaluations, four, six, eight and one, Table 4.

---

A dental case arrives as loose files: an STL intraoral scan, hundreds of CBCT DICOM slices, photographs and PDF reports. Each opens in its own program, scan and CBCT in different coordinate frames, and the spatial, temporal and semantic relations stay in the reviewer's head or inside proprietary software. We present UOS (Unified Oral Scene), an open container that keeps those relations and puts the inside of the teeth, measured by the cone-beam CT (CBCT), and their outside, seen by the scanner, in one scene of 3D Gaussians: small soft ellipsoids that carry a density or a colour. Each layer says whether its values were measured, each alignment carries its residual and who computed it, and what a trained model inferred can be taken out. The Gaussians add no resolution and, at the voxel size of a CBCT, save no space; what they give is one kind of data to draw, to label by tooth and to switch on and off. We release the specification, a validator, 42 synthetic test containers, a reference implementation and a viewer, and follow one simulated patient from end to end. Everything rests on placing the scan on the CBCT. On 24 simulated scans of 12 patients set aside for the test, aligning by the edge of the crowns leaves them a median of 0.14 mm from their true place and no point beyond 0.76 mm. That is no more accurate than other methods done well, but it needs neither the teeth of the CBCT separated nor a grey threshold. The error in people has not been measured. Of nineteen evaluations with criteria set beforehand, four passed at the first attempt, six after a correction and eight failed; in the last, a comparison, our registration beat none of the others. None of this is clinical validation, and UOS remains a proposal until somebody outside the project writes a program that reads it.
