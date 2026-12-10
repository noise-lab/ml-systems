# Syllabus 

## Course Format and Structure

Each lecture will follow the following format:

* **Preparation**. Reading, typically from the textbook. 
* **Lecture/Q&A**. Background/review of the reading, with discussion-driven Q&A.
* **Case study.** This will involve a practical case study or application,
  through a research paper reading, case study example, or hands-on activity.
  Activities will have an accompanying Jupyter Notebook with
  example applications from computer systems to make the concepts more concrete.

Please do the reading before class. Slides and hands-on notebooks are in the
GitHub repository, and a per-meeting [agenda](agenda.md) of what was actually
covered is posted after each class.

All material will be available from the Github repository.

**A note on scope.** Although this course is titled *Machine Learning for
Computer Systems*, the applications are drawn primarily from **computer
networking** (the instructor's area, and the focus of the companion book,
*Machine Learning for Networking*). The machine-learning concepts are general
and transfer across systems domains; the examples, datasets, and assignments are
networking-centric. Come for a practical command of applied ML, taught on real
network data.

## Course Components and Grading

| Component     | Amount |
| --------      | ------ |
| Exams         | 45%    |
| Assignments   | 20%    |
| Project       | 30%    |
| Participation | 5%     |

**Exams.** The course will have a midterm exam and a final exam. Both test your
understanding of the concepts covered in class through a mix of multiple-choice,
yes/no-with-explanation, and short-answer questions.

**Permitted materials are the same on both exams and are printed on the exam
itself.** Each exam is closed-book and closed-notes except for **one 8.5×11-inch
sheet of paper with handwritten notes (both sides permitted)**. No electronic
devices, additional pages, or other materials are permitted. This policy is set
in advance and will not change at exam time.

**Practice materials.** Past midterm and final exams from prior years are posted
for everyone in the [`midterm/`](https://github.com/noise-lab/ml-systems/tree/main/docs/midterm), [`final/`](https://github.com/noise-lab/ml-systems/tree/main/docs/final), and [`combined/`](https://github.com/noise-lab/ml-systems/tree/main/docs/combined) folders of the
course repository, so the same study materials are available to all students.

**Exam scheduling.** Exams are given on the date and at the time announced on
the course's dates sheet and in class; the registrar's exam slot is not used
unless the course says so. The rules:

* **Taking an exam early is fine.** If you have a conflict, ask at least a week
  ahead and we will arrange an earlier sitting, in person or by video conference.
* **Taking an exam late is not. Do not ask to take an exam after the class has
  taken it.** Once an exam has been given, its questions are known to the class.
  A late sitting is then either a different exam, which cannot be graded on the
  same scale as everyone else's, or the same exam under conditions that are not
  fair to the students who took it on time. The whole class is also graded at
  once, so that one rubric and any class-wide adjustments apply to everyone; a
  late exam falls outside that process.
* **Being out of town is not a reason to move an exam.** We can administer the
  exam remotely by video conference at the scheduled time.
* Whether a reason justifies an early sitting is at the instructor's discretion.
  Illness or a family emergency at the time of the exam is handled case by case;
  tell the instructor as soon as you can, before the exam if at all possible.

**Assignments.** The course will have approximately 3-5 hands-on programming
assignments (one every other week). These assignments will be logical
extensions of hands-on assignments in class. If you have a laptop, you should
be able to complete these assignments on personal computing equipment. If you
need computing resources, please ask.

**All assignment release dates and due dates are published on the course
schedule at the start of the term, and we adhere to that schedule**, so you can
plan your work from day one. Each assignment includes an **up-front grading
rubric** so you know exactly how it will be evaluated, and submission
instructions are posted with each assignment.

**Important:** Assignments will be graded primarily for completion. While we
encourage the use of AI tools to assist with assignment completion (with proper
acknowledgment and explanation of your prompting approach), the key learning
objective is understanding the underlying concepts. We reserve the right to test
your understanding of assignment topics through various means including pop
quizzes in class, oral examinations, midterm/final exams, or other assessment
methods to ensure you have grasped the fundamental concepts behind the code.

**[Project.](assignments/project.md)** The course will have a small project,
in groups of up to three (four if the project warrants it, with a clear
division of labor). There are three options:

1. **ML/Net Leaderboard.** Reproduce or extend one of the best-known machine
   learning results in computer networking from the nPrint/pcapML
   [leaderboard](https://nprint.github.io/benchmarks/).

2. **Extensions to existing libraries.** Add feature representations or other
   capabilities to a library we use in class (netml, nPrint/pcapML, or
   another public library) and measure whether they help. You are graded on
   your own code, tests, and evaluation, not on whether the upstream
   maintainers accept a pull request.

3. **Research.** An independent research project involving machine learning
   and computer systems, better suited to students comfortable with
   open-ended problems. Must be approved by the instructor on the basis of a
   concrete proposal.

**Proposal.** Due Monday of Week 5 at 11:59 p.m. (Chicago). One page, as a
PDF or a Markdown file; one proposal per group is fine, but list every member
and what each one will do. It should give the title, the problem and why it matters, the
data, the models you expect to try, how you will evaluate them, and what you
expect to learn. If an item does not apply to your project (a library
extension has no dataset to describe, say), say what you will build and what
the deliverables are instead. The proposal is graded for completion; its
purpose is to catch scope and data problems early.

**Final deliverable.** Code the instructor can run end to end with a clear
entry point, plus a written report in any reasonable format. Submission
details, past examples, and the rubric are on the
[project page](assignments/project.md).

**Participation.** I do not take attendance; it is my job to make this course
interesting and something you find worth your time. If you find it is not, I
encourage you to find a way to get me that feedback (directly if you feel
comfortable, anonymously or indirectly otherwise). On the other hand, I do
encourage you to participate in discussions and be an active member of the
class. Simply put, don't just complete the assignments and ace the exams:
We're all members of a collective community here, and you often have as much
to teach the rest of the class, through your questions and perspectives, as I
do. Lack of participation deprives you of the experience of that interaction,
and deprives others of your valuable perspective. Come to class, be engaged.
We may have occasional in-class quizzes to track your engagement with the
material. These will be included in the participation grade, if applicable;
don't worry if you miss one.

Participation is graded on the **quality of your contribution — not on
attendance, and not on whether your questions or answers are "right."** A
thoughtful question or a wrong-but-honest attempt that moves the discussion
forward earns full marks.

| Component | What earns full marks |
|---|---|
| **In-class engagement** | Actively takes part in discussion-driven Q&A, case studies, and hands-on activities; asks and answers questions. |
| **Quality of contribution** | Questions and comments advance the discussion and surface useful perspectives — graded on thoughtfulness and engagement, not on being correct. |
| **Reading responses (optional)** | Thoughtful responses to assigned readings that raise good questions or connections (see below). |
| **In-class quizzes/activities** | Good-faith participation in occasional engagement checks; missing an occasional one is fine. |

**Optional Reading Responses.** Students may optionally submit reading
responses on any of the assigned readings. These responses help me identify
topics that would benefit from additional coverage or attention in class.
Submitting thoughtful reading responses can count toward your participation
grade.

## Prerequisites

There are **no prerequisites** for this course. Some familiarity with
programming (Python) and with basic computer networking concepts is helpful,
and the course reviews the networking background it needs, particularly as it
pertains to network measurement/management and data collection. If you want a
refresher on networking or systems basics, see the resources at the bottom of
this page.

## Late Policy

We understand that sometimes life events occur and that it's not always
possible to meet every deadline. As such, we are willing to accept late
assignments according to the following policy:

* You start the term with a grace period "balance" of 96 hours.
* Each assignment will be due at 11:59 p.m. (Chicago Local Time) on the due date.
* For each assignment, every hour late (or fraction thereof) that you turn in
    the assignment will subtract one hour from your grace-period balance. For
    example, if you turn in your assignment at 1:02 a.m. the morning after the
    due date, we will count this as two hours against your grace period.
* As long as your grace period balance is positive, you can turn in any
    assignment late without penalty. The grace period balance is recalculated 
    on every last submission.
* Once your grace period balance reaches zero, you will receive half credit for
    any assignment that you turn in, as long as you turn it in within one week of
    the due date. If your grace period balance is zero and you turn in an
    assignment more than one week late, you will receive no credit for the
    assignment. Important: You must still turn in all assignments to pass the
    course, even if you receive zero points on an assignment. Turning in all
    assignments is a necessary condition for passing.
* Excuses with medical documentation are a legitimate exception and will not
    count against your late period. Any other reasons for lateness—including but
    not limited to interviews, conferences, etc.—are not legitimate excuses and
    any resulting lateness will count against your grace period.

### How lateness is measured

Your submission is whatever is in your course repository on GitHub when we
pull it; we do not accept submissions by email or Slack. Submission times are
read from git history, by one rule:

* **The submission time is the timestamp of the earliest commit in which the
  submitted file had exactly the content we grade** (its content on your
  default branch when we pull). Moving or renaming a file, committing it again
  unchanged, or reverting a commit and then restoring it does not change the
  submission time, because the graded content already existed earlier.
* **A substantive change after the deadline moves the submission time to
  that change,** because the version we grade did not exist until then. A
  minimal touch-up (fixing a typo, a link, or an image path) keeps the earlier
  time. To decide what counts as minimal, we use a threshold: if at least 98%
  of the file's lines are unchanged, the earlier time stands. The threshold is
  arbitrary; it is set to capture the common case of a small fix, and anything
  larger is a new submission.
* If an assignment consists of several files, the newest of them sets the
  submission time.
* Project work that lives in a group repository is dated by the earliest
  repository in which it appears (your own repository or the group repository
  your pointer file names), so the group's commit counts for every member.
* Revising work after you receive feedback (project work, or any assignment
  we say may be revised) does not change its submission time: the first
  version turned in counts.
* **Do not rebase, squash, amend, or force-push work you have turned in.**
  Rewriting git history stamps every rewritten commit with the time of the
  rewrite, so work that was on time looks late. Sync with the course template
  with a plain `git pull` (a merge), not `git pull --rebase`. If you have
  already rewritten history, say so on your Gradebook issue and name the
  original commit; we will check it, but the burden is on you to show it.
* Times are the commit timestamps recorded in git, compared against the due
  time in Chicago local time. The "Gradebook" issue in your repository shows
  the submission time and late hours we computed for each assignment. If it
  looks wrong, reply on that issue naming the commit you believe should count;
  we re-check from git history.

## Communication and Response Times

Slack is our primary channel for questions about the course and assignments.

* **Post in the public course channel — it is your best bet for a fast answer.**
  If you are wondering about something, someone else usually is too. We expect
  students to help answer one another's questions: peer answers spread the load
  and resolve common questions quickly, and the course staff monitors the
  public channels and will step in as needed.
* **We aim to respond to questions in the public channel within one business
  day** (within 24 hours, not counting weekends and holidays). We will try to be
  responsive but make no firm guarantee on turnaround.
* **Direct messages carry no response-time expectation.** Reserve DMs for
  personal matters (grades, accommodations, anything sensitive). If you want a
  quick answer to a course or assignment question, post in the public channel
  instead of sending a DM.
* For anything urgent or sensitive, email the instructor directly.

## Academic Honesty and Integrity

You are taking this class to learn. My goal is to teach you new concepts---any
attempts to circumvent that deprive you of the process of learning.  To that
end, you are responsible for doing your own work in this class. 

You may talk to the course staff and to other students (past and present)
about any assignments in this class. You can work together in discussing
**how** you approached a particular problem, as long as you acknowledge who
you worked with. 

"Modern" coding indeed involves a lot of copy/paste/adaptation of existing
code blocks, and such adaptation is permissible, within reason. If you find
approaches and solutions on the Internet to various problems in this class,
you are welcome to borrow ideas and approaches (and even copy code snippets,
with acknowledgment and links). **Please acknowledge all collaborators and
sources.** 

The primary activity that is not permitted it copying a solution
verbatim; if you find yourself running code that has been copy/pasted from
anywhere, pause and think. Ask the staff if you have questions about this
policy.

The University of Chicago has formal policies related to academic honesty and
plagiarism. We abide by these standards in this course. Depending on the
severity of the offense, you risk being dismissed altogether from the course.

No collaboration is permitted on quizzes or exams. All work submitted for the
project must properly cite ideas and work that are not those of the students
in the group.

## Use of AI Tools and Large Language Models

I acknowledge and even expect that you will use large language models (LLMs)
and other AI tools for assistance in completing assignments. This is perfectly
acceptable and encouraged. However, you are expected to understand the output
these tools generate.

AI-assisted coding improves efficiency, but only if you understand its outputs.
Just as I would not be able to evaluate an LLM-produced essay in philosophy if
I didn't understand the subject matter, these tools do you no good if you cannot
understand, evaluate, improve, debug, and iterate on their output.

Therefore, you are allowed to use AI tools to help automate anything you are
confident that you understand well enough to implement manually yourself. This
approach best simulates the real world, where you will inevitably need to know
how to use these tools well and to your advantage, but you will ultimately be
responsible for understanding the software and code that you produce.

When using AI tools, please acknowledge their use in your submissions and be
prepared to explain and defend any code or solutions you submit.

## Kindness, Respect, and Free Expression

Topics in this course, particularly those that touch on ethics, policy, the
law, and society,  may touch on topics that challenge your existing thinking,
and certain discussions may make you feel uncomfortable or challenged. 

To this end, we seek to make this class an inclusive environment, one of
mutual respect for others. The University of Chicago is committed to the
principles of free expression, and part of my duty as your instructor is to
help foster that environment. 

To achieve the vibrant intellectual atmosphere we aim for, an environment of
respect for each other is of utmost importance. Every person should conduct
themselves with integrity, compassion, and thoughtfulness so everyone feels
comfortable participating and benefits from a collective learning experience.

Think not only of what you say but *how* you say it.  

Participation and speaking up is critical to the vibrant intellectual
environment we all want to create among ourselves. I may not always be clear
in my own presentation (and I also make plenty of mistakes), but I will not
know that unless you speak up. If you have a question, there's a good chance
half of the class is probably thinking the same thing. Be bold.  

Finally, think about when to step back, so that everyone can have a chance to
speak.  To that end, I typically make a concerted effort to step back from
discussions myself---viewing my role as more of a facilitator---so that you
can feel free to speak. If I announce (or allude to) my opinion on a matter in
front of the class, that may make some of you less eager to share your own
viewpoints, which is also a fail.
