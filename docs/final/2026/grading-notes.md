# Grading notes: Machine Learning for Computer Systems final, Autumn 2026

These are the instructor's decisions about this exam, and grading must follow them. The `grade-exam` skill reads this file before grading and before any grade is entered or returned. A note that changes scoring is also copied onto the part as a `note:` in `rubric.yaml`, so the grader applies it. This file is the source of truth, and the two must agree. The exam was given in class on Fri 2026-12-04 (Meeting 18). It is 50 points on 6 pages, and its source is in `~/Dropbox/Tmp/exams/ml-systems/final/2026/` (published in `ml-systems/docs/final/2026/`).

## Standing policy

The instructor's standing grading policy applies here as it does to every exam:
- benefit of the doubt on marks;
- the higher of two independent grades;
- partial credit everywhere;
- one correct reason answers "why or why not";
- a correct answer not in the key gets credit;
- ambiguity goes to the student;
- a class-wide fix never lowers a score.

It is written out in the `grade-exam` skill (instructor-tools) and built into the grader's prompts. This file records only the decisions specific to this exam.

## Who took it where (2026-12-04)

Most students took the exam in class. A few took it at another time or place under arrangements made in advance (remotely with a TA on Zoom, or in a separate room); their copies were scanned or emailed and added to the scans.

## Raised during the exam

- **Q13(b), the vertical axis of the plot used to choose the number of principal components.** During the exam, a student pointed out that the question is ambiguous. "The same shape of plot" can mean the variance explained, as in a scree plot, or the variance left unexplained, such as remaining variance or reconstruction error. The second falls with the number of components, just as the k-means curve falls with K. **Decision: both readings earn the full 0.5 point.** So do eigenvalue, explained-variance ratio, and cumulative variance explained. The key already listed both readings; this is now also a `note:` on part 13b in `rubric.yaml`.

## Scans

- 11 copier emails from tree2 (files 0516_001 to 0516_336, contiguous, 336 pages = 56 exams) plus three remote exams emailed by the students (6 pages each), appended last: 354 pages, 59 exams. One remote exam was emailed twice; the duplicate (byte-identical) was dropped, and the remaining exam was taken from the email thread.
- Merged into `final-scans/final-master.pdf`, every page checked against its source; originals in `final-scans/raw/`. Backed up off-site.

## Roster (2026-12-04)

59 exams, 59 active students: everyone took the final. Seven name boxes were checked by eye and recorded under `matches:` in overrides.yaml. The OCR first matched one exam to the wrong one of two students with the same last name; the other student's name is clear on a different exam, so the two were swapped by eye.

## Grader settings (2026-12-04)

`image_if_confidence: 0.8`, `second_opinion: higher`, `ambiguous_bubbles: favor_student`, per the standing policy. They were not in the committed rubric; they were added before the first grading run. Many students used light pencil on the select-all questions (Q8, Q18, Q20); light fills read as ambiguous and resolve in the student's favor.

## Bubble reading fix (gradescope, 2026-12-04)

On several sheets the bubble block on page 3 (Q7c, Q8) and page 5 (Q18, Q20) was projected about half a row off, and the two printed columns of a question were off by different amounts, so options were read from their neighbours. Bubbles are now located per printed column, with a wider search. Light pencil (grey about 220 on paper at 255) had read as blank; it now reads as ambiguous, so `favor_student` applies. All 83 readings that changed were checked by eye against the page; every regraded part kept the higher score.

## Decisions while grading (2026-12-04)

Five reviewers each reread one block of questions against every scan crop below full marks, every flagged mark, and the class splits in `analysis.md`. Their rubric notes are in `rubric.yaml` (marked "Review Dec 4 2026"); every regraded part kept the higher of the old and new score, and per-answer raises are `points:` overrides. No score was lowered.

Class-wide decisions:

- **Q18 (k-NN), option C ("prediction compares to every training point"):** credited whether marked or blank. The k-NN slide teaches storing the training set in a k-d tree for fast lookup, so leaving C blank is a reasonable reading; 34% did. B stays wrong (the slide is titled "No Parameters, No Training").
- **Q16g (what-if analysis):** N also earns full credit. The lecture called what-if analysis "the open dream ... the one nobody has delivered yet", the same reasoning that makes H an N. 20% wrote N.
- **Q16c ("routers cannot export flow records"):** R also earns full credit, read as a stated reason taken at face value, the reading already accepted for H. Judgement call: the Data lecture teaches that routers export NetFlow/IPFIX, so C could be meant to test that fact. 25% wrote R.
- **Q15:** the grader had docked 14 exams for a set ("missing {H}") that the answer contained, on a second line; the note tells it to read the whole answer, and those exams were raised.
- **One correct reason answers the question (standing policy 4)**, where the grader had used the model answer as a checklist: 2a (either reason why one line fits badly), 9 (any one reason the batch result differs), 12c (any one correct reason), 17a (generation alone answers "how does it generate"; describing the NetDiffusion pipeline earns partial credit), 19c (lower load on the chosen channel is a valid scalar reward).
- **Q4a (SSRC):** descriptions of the stream identifier ("participant id", "RTP ID", "stream label") earn full credit. IP addresses and ports do not: through the SFU every stream came from the same server address, and the assignment notebook says the SSRC identifies the source without IP addresses.
- **Q6:** a boundary drawn across both sides with every region labelled correctly keeps the label point; an exact step boundary earns the line credit.
- **Q7a/7b:** a lone vertical stroke is the numeral 1, an unsimplified expression equal to 1 is accepted, and the unit is optional.
- **Q13b:** the in-exam decision (both readings of the vertical axis earn the full 0.5) was applied to every exam.
- **Marks read by eye** (recorded per exam in `overrides.yaml`): light pencil fills on Q3a, Q8 and Q18 counted as marks; a crossed-out No with Yes filled read as Yes; a star drawn beside an option counted as marking it; light-pencil numbers in 13a and 21a/21b read.

## Released (2026-12-04)

Grades entered in the gradebook, posted to each student's Gradebook issue, and the graded exam returned to each student's repo the evening of the exam. Regrade requests: comment on the Gradebook issue.

## Regrade batch log

- **2026-12-10.** 2 regrade requests about the final on Gradebook issues,
  covering 3 parts, and 3 other notes. All answered on the issue. On
  individual reading, 2 parts went up on one exam (Q2a, a reason in the
  key worded differently; Q12c, half credit for a partly right reason);
  1 part was kept as graded (an option left blank, checked on the scan).
  1 of 59 students went up; nobody went down. Class mean 47.24 → 47.26
  of 50 (median 47.75, unchanged).
