# Abstract for the arXiv submission form

**Status:** draft of 1 January 2027, **not approved by the author**. Nothing can be submitted until the author
settles every red mark of [`uos-white-paper.tex`](uos-white-paper.tex): consent for case A, ethics committee,
funding, competing interests, use of AI tools, names to thank, the tag of the code, and two fields that are
being added to the format.

**Rules for this field:** plain text, no LaTeX, at most 1,920 characters (this draft: 1,889). The PDF opens
with this same text, so change both together. Every figure here must appear in the paper with the same scope.

Where the paper gives each figure: 16 containers, "Conformance, and what openness means here"; sixteen
evaluations, the table of evaluations; 24 scans, 12 patients and 0.14 mm, "Placing the CBCT on the scan"; 22 of
24 outside 1.5 mm, "What did not work" (two of the 24 are within the limit); 33 to 56 of 68 quadrants,
"Giving everything its tooth"; overjet, "Reading the rest of the case".

---

A dental case arrives in pieces: an intraoral scan, a cone-beam CT (CBCT), photographs and reports, each in its own format, while the relations between them stay inside the software that computed them. We present UOS (Unified Oral Scene), an open container that keeps those relations, and a way to put the volume and the surface of one mouth on a single primitive, the 3D Gaussian. The density measured by the CBCT and the appearance of the scanned teeth and gum become layers in one frame. Each layer says whether its values were measured; layers can be shown or hidden, a tooth can be selected, and what a model inferred can be removed. The format also carries every registration with its residual and author, a dental record that states its own gaps, and the contradictions between sources. The Gaussians add no resolution: they recover nothing the CBCT did not sample, and the appearance layer is a reconstruction, not a measurement. We release the specification, schemas, a validator, 16 synthetic conformance containers and a reference implementation, and follow one simulated patient from end to end. Sixteen evaluations were judged against criteria written before the run. On 24 simulated scans of 12 patients set aside for the test, a new scan-to-CBCT registration leaves the crowns a median of 0.14 mm from their true place, where the previous one left 22 of 24 outside 1.5 mm; its error in people has not been measured. Given the patient's list of teeth, numbering a scan with gaps improves from 33 to 56 of 68 quadrants, and overjet agrees with two clinicians as well as they agree with each other. Overbite, reports in prose, two local language models and the sharpness of the appearance layer missed their criteria and are reported in the same detail. None of this is clinical validation, and UOS remains a proposal until a second, independent implementation reads its files.
