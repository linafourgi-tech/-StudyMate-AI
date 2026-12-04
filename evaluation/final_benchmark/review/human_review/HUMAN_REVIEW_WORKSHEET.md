# StudyMate AI — blinded question-quality review

**Reviewer:** ______  **Date:** ______

Thank you for reviewing. You will score **49 quiz questions** generated from the two original lectures (Ethics, Project Management) by **three different methods**. Which method wrote each question is deliberately hidden. Please do **not** open the benchmark pull request, `evaluation/final_benchmark/results/`, or any other benchmark file until you have submitted your scores: those files identify the methods.

## How to score

1. For each item, check the question against the lecture. `LECTURE_PAGES.md` has the extracted text of every cited page, and you may also open the original PDFs.
2. Score **Grounding, Correctness, Clarity, Distractors** 0, 1 or 2 using the rubric below. For **short-answer** items write `n/a` for Distractors.
3. Judge the question as a student would see it. The *marked answer* is the answer the method claims is correct, and the *answer evidence* is the quotation it gave as support. The evidence may be wrong or not a real quotation; check it against the lecture.
4. Enter scores and a short justification in `human_review_scores.csv` (one row per item ID). Leave a cell blank if you cannot judge it; do not guess a zero.
5. Work independently: please don't use an AI assistant for scoring, so that this review stays independent of the existing AI-assisted scores.

Notes: internal citation tags were removed from the question text for blinding (the cited page is listed under each item). Some items look alike or are identical because the same topic was asked more than once; score each one on its own.

## Rubric (from `evaluation/quality_rubric.md`)

**Reviewer instructions:** Check the generated question against its lecture text, then choose 0, 1, or 2 for each criterion. Record a short justification and reviewer ID. Do not mark unanswered categories as zero: leave them blank / `null` until reviewed.

| Question criterion | 0 | 1 | 2 |
|---|---|---|---|
| Grounding | Not supported by lecture | Partially supported / vague | Fully supported by the supplied lecture |
| Correctness | Wrong answer or misinformation | Partly correct / ambiguous | Correct, unique answer |
| Clarity | Confusing or impossible to understand | Understandable with minor issues | Clear and specific question |
| Distractors | Missing, duplicates, or clearly invalid | Some distractors are too easy | Three distinct, plausible wrong answers |

**Question quality:** `(grounding + correctness + clarity + distractors) / 8 × 100%`.

| Feedback criterion | 0 | 1 | 2 |
|---|---|---|---|
| Grading | Incorrect student score | Partly correct | Correct score relative to reference |
| Evidence | Unsupported or misleading explanation | Partial citation/evidence | Explanation demonstrably supported by lecture |
| Usefulness | No actionable explanation | Vague advice | Explains why, teaches correct concept |

**Feedback quality:** `(grading + evidence + usefulness) / 6 × 100%`.

Optional: use two independent reviewers for a subset and report agreement; investigate disagreements. Rubric scores describe a human judgment, not automated ground truth. Scoring can be subjective.

---

## H01 — Ethics lecture — multiple choice
**Planned topic:** Respect for Life, Law, and the Public Good

**Question:** According to the lecture, what must engineers have a duty to prioritize?

**Options:**
- Company profits and market share
- The health, safety, and welfare of the public
- Personal career advancement and recognition
- Strict adherence to corporate timelines

**Marked answer:** The health, safety, and welfare of the public

**Answer evidence (as given):** Engineers have a duty to prioritize the health, safety, and welfare of the public.

**Cited page(s):** 4

---

## H02 — Ethics lecture — multiple choice
**Planned topic:** Accuracy and Rigour

**Question:** According to the lecture, striving for accuracy and rigor involves ensuring that work is based on what elements?

**Options:**
- Quick estimations and outdated methodologies
- Reliable data and methods
- Strictly financial projections and market trends
- Intuitive guesses and personal experience

**Marked answer:** Reliable data and methods

**Answer evidence (as given):** ensuring that their work is based on reliable data and methods.

**Cited page(s):** 6

---

## H03 — Ethics lecture — multiple choice
**Planned topic:** Accuracy vs. Rigour

**Question:** How is the focus of rigor defined in the comparison table?

**Options:**
- Using the right process
- Getting the right answer
- A survey result that correctly reflects the population
- Data analysis, measurement, reporting

**Marked answer:** Using the right process

**Answer evidence (as given):** Using the right process.

**Cited page(s):** 7

---

## H04 — Project Management lecture — short answer
**Planned topic:** w3_Project management, risk management, change management and applications in business

**Question:** What are the core components of change management outlined in the lecture?

**Marked answer:** Planning for Change, Communication, Training and Support, Implementation, and Sustainability.

**Answer evidence (as given):** Core Components of Change Management: Planning for Change, Communication, Training and Support, Implementation, Sustainability

**Cited page(s):** 16

---

## H05 — Project Management lecture — multiple choice
**Planned topic:** Project Management Applications in Business Life for Engineers

**Question:** Which engineering application area involves upgrading machinery or redesigning workflows to improve production efficiency and reduce waste?

**Options:**
- Product Development
- Manufacturing Process Optimization
- Research and Development (R&D)
- Quality Assurance and Compliance

**Marked answer:** Manufacturing Process Optimization

**Answer evidence (as given):** Manufacturing Process Optimization

**Cited page(s):** 7

---

## H06 — Project Management lecture — multiple choice
**Planned topic:** TÜBİTAK 2209 Project Programs for

**Question:** What is the maximum support amount for the TÜBİTAK 2209-A University Students Research Projects Support Program?

**Options:**
- 9,000 TL
- 12,000 TL
- 15,000 TL
- 20,000 TL

**Marked answer:** 9,000 TL

**Answer evidence (as given):** 9,000 TL

**Cited page(s):** 9

---

## H07 — Project Management lecture — multiple choice
**Planned topic:** What is the PMP Certification?

**Question:** How many questions are included in the PMP exam structure?

**Options:**
- 150 questions
- 180 questions
- 200 questions
- 220 questions

**Marked answer:** 180 questions

**Answer evidence (as given):** 180 questions

**Cited page(s):** 8

---

## H08 — Ethics lecture — multiple choice
**Planned topic:** Accuracy and Rigour

**Question:** What does striving for accuracy and rigor involve in terms of methods and data?

**Options:**
- Using sound engineering principles and ensuring work is based on reliable data and methods
- Relying solely on historical assumptions without updating knowledge
- Prioritizing speed over the verification of data sources
- Using outdated technologies to maintain consistency

**Marked answer:** Using sound engineering principles and ensuring work is based on reliable data and methods

**Answer evidence (as given):** This involves using sound engineering principles, staying updated with the latest knowledge and technologies, and ensuring that their work is based on reliable data and methods.

**Cited page(s):** 6

---

## H09 — Project Management lecture — multiple choice
**Planned topic:** Project Management Applications in Business Life for Engineers

**Question:** According to the lecture, which term completes the statement? "Project Management Applications in Business Life for Engineers Project management is essential for engineers across various industries, helping them deliver complex projects _____, on time, and within budget."

**Options:**
- constraints
- deliverable
- descriptive
- efficiently

**Marked answer:** efficiently

**Answer evidence (as given):** Project Management Applications in Business Life for Engineers Project management is essential for engineers across various industries, helping them deliver complex projects efficiently, on time, and within budget.

**Cited page(s):** 7

---

## H10 — Project Management lecture — short answer
**Planned topic:** Project Management Fundamentals

**Question:** What term defines the boundaries of a project, specifying what will be delivered and what will not?

**Marked answer:** Scope

**Answer evidence (as given):** Scope Scope defines the boundaries of the project—what will be delivered and what will not.

**Cited page(s):** 3

---

## H11 — Project Management lecture — multiple choice
**Planned topic:** What is the PMP Certification?

**Question:** According to the lecture, which term completes the statement? "The PMP _____ demonstrates that a project manager has the experience, education, and competency to lead and direct projects."

**Options:**
- accommodation
- certification
- documentation
- participation

**Marked answer:** certification

**Answer evidence (as given):** The PMP certification demonstrates that a project manager has the experience, education, and competency to lead and direct projects.

**Cited page(s):** 8

---

## H12 — Project Management lecture — multiple choice
**Planned topic:** What is the PMP Certification?

**Question:** How many domains are covered in the PMP exam structure?

**Options:**
- 2 domains
- 3 domains
- 4 domains
- 5 domains

**Marked answer:** 3 domains

**Answer evidence (as given):** 3. Exam Structure 180 questions (multiple-choice, matching, hotspot, etc.) Covers threedomains: People (team leadership and communication) Process (technical project management) Business Environment (alignment with organizational strategy

**Cited page(s):** 8

---

## H13 — Project Management lecture — short answer
**Planned topic:** Project Management Fundamentals

**Question:** According to the lecture, fill in the missing term: "A project is a temporary endeavor _____ to create a unique product, service, or result."

**Marked answer:** undertaken

**Answer evidence (as given):** A project is a temporary endeavor undertaken to create a unique product, service, or result.

**Cited page(s):** 2

---

## H14 — Ethics lecture — short answer
**Planned topic:** w2 Ethical principles and standards used in engineering practices

**Question:** What is the stated purpose of ethical principles in engineering practices according to the lecture?

**Marked answer:** Ethical principles in engineering practices are essential for ensuring that engineers conduct their work responsibly and with integrity.

**Answer evidence (as given):** Ethical principles in engineering practices are essential for ensuring that engineers conduct their work responsibly and with integrity.

**Cited page(s):** 1

---

## H15 — Ethics lecture — multiple choice
**Planned topic:** Accuracy and Rigour

**Question:** Which of the following describes what striving for accuracy and rigor involves for engineers?

**Options:**
- Using sound engineering principles, staying updated with the latest knowledge, and ensuring work is based on reliable data and methods
- Relying solely on intuition and past experiences without new data
- Delegating all technical analysis to non-technical stakeholders
- Focusing exclusively on reducing project budgets

**Marked answer:** Using sound engineering principles, staying updated with the latest knowledge, and ensuring work is based on reliable data and methods

**Answer evidence (as given):** This involves using sound engineering principles, staying updated with the latest knowledge and technologies, and ensuring that their work is based on reliable data and methods.

**Cited page(s):** 6

---

## H16 — Ethics lecture — short answer
**Planned topic:** Honesty and Integrity

**Question:** What specific actions are included in upholding the highest standards of honesty and integrity for engineers?

**Marked answer:** Being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Answer evidence (as given):** This includes being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Cited page(s):** 3

---

## H17 — Project Management lecture — multiple choice
**Planned topic:** What is the PMP Certification?

**Question:** How many months of project management experience are required for candidates with a four-year degree to apply for the PMP exam?

**Options:**
- 12 months
- 24 months
- 36 months
- 48 months

**Marked answer:** 36 months

**Answer evidence (as given):** To apply for the PMP exam, candidates must have:
A four-year degree (or equivalent),
36 months of project management experience,

**Cited page(s):** 8

---

## H18 — Ethics lecture — multiple choice
**Planned topic:** Accuracy and Rigour

**Question:** According to the lecture, what does striving for accuracy and rigor involve?

**Options:**
- Using sound engineering principles, staying updated with the latest knowledge and technologies, and ensuring work is based on reliable data and methods
- Relying solely on historical data without considering new technologies
- Avoiding peer review processes to save time
- Focusing only on the final reporting without checking intermediate data

**Marked answer:** Using sound engineering principles, staying updated with the latest knowledge and technologies, and ensuring work is based on reliable data and methods

**Answer evidence (as given):** This involves using sound engineering principles, staying updated with the latest knowledge and technologies, and ensuring that their work is based on reliable data and methods.

**Cited page(s):** 6

---

## H19 — Project Management lecture — multiple choice
**Planned topic:** TÜBİTAK 2209 Project Programs for

**Question:** What is the maximum support amount for the TÜBİTAK 2209-A University Students Research Projects Support Program?

**Options:**
- 6,000 TL
- 9,000 TL
- 12,000 TL
- 15,000 TL

**Marked answer:** 9,000 TL

**Answer evidence (as given):** •Maximum support amount: 9,000 TL.

**Cited page(s):** 9

---

## H20 — Ethics lecture — short answer
**Planned topic:** Honesty and Integrity

**Question:** What specific professional responsibilities do engineers have regarding honesty and integrity?

**Marked answer:** Engineers must uphold the highest standards of honesty and integrity, including being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Answer evidence (as given):** Engineers must uphold the highest standards of honesty and integrity. This includes being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Cited page(s):** 3

---

## H21 — Ethics lecture — multiple choice
**Planned topic:** Accuracy vs. Rigour

**Question:** According to the lecture, which term completes the statement? "Rigour Rigour Accuracy The _____, consistency, and strictness in applying methods or standards."

**Options:**
- business
- construction
- continuously
- thoroughness

**Marked answer:** thoroughness

**Answer evidence (as given):** Rigour Rigour Accuracy The thoroughness, consistency, and strictness in applying methods or standards.

**Cited page(s):** 7

---

## H22 — Ethics lecture — short answer
**Planned topic:** Honesty and Integrity

**Question:** What specific actions are included in upholding the highest standards of honesty and integrity for engineers?

**Marked answer:** Being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Answer evidence (as given):** This includes being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Cited page(s):** 3

---

## H23 — Project Management lecture — short answer
**Planned topic:** Project Management Fundamentals

**Question:** What term defines the series of phases that a project goes through from initiation to closure?

**Marked answer:** Project Life Cycle

**Answer evidence (as given):** Project Life Cycle

**Cited page(s):** 3

---

## H24 — Ethics lecture — short answer
**Planned topic:** w2 Ethical principles and standards used in engineering practices

**Question:** What is the overall purpose of ethical principles in engineering practices according to the lecture?

**Marked answer:** Ensuring that engineers conduct their work responsibly and with integrity.

**Answer evidence (as given):** Ethical principles in engineering practices are essential for ensuring that engineers conduct their work responsibly and with integrity.

**Cited page(s):** 1

---

## H25 — Ethics lecture — short answer
**Planned topic:** w2 Ethical principles and standards used in engineering practices

**Question:** According to the lecture, what is the purpose of ethical principles in engineering practices?

**Marked answer:** To ensure that engineers conduct their work responsibly and with integrity.

**Answer evidence (as given):** Ethical principles in engineering practices are essential for ensuring that engineers conduct their work responsibly and with integrity.

**Cited page(s):** 1

---

## H26 — Ethics lecture — multiple choice
**Planned topic:** Respect for Life, Law, and the Public Good

**Question:** According to the lecture, what must engineers have a duty to prioritize?

**Options:**
- The health, safety, and welfare of the public
- Company profits and market expansion
- The minimization of project costs above all else
- Personal career advancement and recognition

**Marked answer:** The health, safety, and welfare of the public

**Answer evidence (as given):** Engineers have a duty to prioritize the health, safety, and welfare of the public.

**Cited page(s):** 4

---

## H27 — Ethics lecture — short answer
**Planned topic:** Honesty and Integrity

**Question:** What specific actions are included under the requirement for engineers to uphold honesty and integrity according to the text?

**Marked answer:** Being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Answer evidence (as given):** This includes being truthful in all professional communications, avoiding deception, and taking steps to prevent or report corrupt practices.

**Cited page(s):** 3

---

## H28 — Project Management lecture — multiple choice
**Planned topic:** Project Management Applications in Business Life for Engineers

**Question:** Which engineering application area specifically involves using tools like Gantt charts, WBS, and Agile methodologies to plan, design, prototype, test, and launch new products?

**Options:**
- Product Development
- Construction and Infrastructure Projects
- Manufacturing Process Optimization
- Energy and Environmental Projects

**Marked answer:** Product Development

**Answer evidence (as given):** 1. Product Development
• Engineers use project management to plan, design, prototype, test, and launch new products.
• Tools like Gantt charts, Work Breakdown Structures (WBS), and Agile methodologies help manage timelines and resources.

**Cited page(s):** 7

---

## H29 — Ethics lecture — short answer
**Planned topic:** Honesty and Integrity

**Question:** According to the lecture, fill in the missing term: "Engineers must uphold the _____ standards of honesty and integrity."

**Marked answer:** highest

**Answer evidence (as given):** Engineers must uphold the highest standards of honesty and integrity.

**Cited page(s):** 3

---

## H30 — Ethics lecture — multiple choice
**Planned topic:** Accuracy and Rigour

**Question:** According to the lecture, which term completes the statement? "Engineers should strive for accuracy and _____ in their work."

**Options:**
- build
- cover
- error
- rigor

**Marked answer:** rigor

**Answer evidence (as given):** Engineers should strive for accuracy and rigor in their work.

**Cited page(s):** 6

---

## H31 — Project Management lecture — short answer
**Planned topic:** Project Management Fundamentals

**Question:** What is the definition of a project given in the lecture?

**Marked answer:** A project is a temporary endeavor undertaken to create a unique product, service, or result.

**Answer evidence (as given):** •A project is a temporary endeavor undertaken to create a unique product, service, or result.

**Cited page(s):** 2

---

## H32 — Ethics lecture — multiple choice
**Planned topic:** Accuracy vs. Rigour

**Question:** In the comparison between accuracy and rigour, what is defined as 'Getting the right answer'?

**Options:**
- Rigour
- Accuracy
- Consistency
- Methodology

**Marked answer:** Accuracy

**Answer evidence (as given):** Getting the right answer.

**Cited page(s):** 7

---

## H33 — Project Management lecture — multiple choice
**Planned topic:** TÜBİTAK 2209 Project Programs for

**Question:** What is the maximum support amount for the TÜBİTAK 2209-A University Students Research Projects Support Program?

**Options:**
- 8,000 TL
- 9,000 TL
- 12,000 TL
- 15,000 TL

**Marked answer:** 9,000 TL

**Answer evidence (as given):** 9,000 TL

**Cited page(s):** 9

---

## H34 — Ethics lecture — short answer
**Planned topic:** w2 Ethical principles and standards used in engineering practices

**Question:** According to the lecture material, why are ethical principles in engineering practices essential?

**Marked answer:** Ethical principles in engineering practices are essential for ensuring that engineers conduct their work responsibly and with integrity.

**Answer evidence (as given):** Ethical principles in engineering practices are essential for ensuring that engineers conduct their work responsibly and with integrity.

**Cited page(s):** 1

---

## H35 — Ethics lecture — multiple choice
**Planned topic:** Respect for Life, Law, and the Public Good

**Question:** According to the lecture, which term completes the statement? "Engineers have a duty to _____ the health, safety, and welfare of the public."

**Options:**
- challenges
- committees
- emphasize
- prioritize

**Marked answer:** prioritize

**Answer evidence (as given):** Engineers have a duty to prioritize the health, safety, and welfare of the public.

**Cited page(s):** 4

---

## H36 — Ethics lecture — multiple choice
**Planned topic:** Accuracy vs. Rigour

**Question:** Based on the comparison table, what is the definition of Accuracy?

**Options:**
- The thoroughness, consistency, and strictness in applying methods or standards.
- The degree to which results or statements are correct and free from error.
- Using the right process.
- The application of peer review and research design.

**Marked answer:** The degree to which results or statements are correct and free from error.

**Answer evidence (as given):** The degree to which results or statements are correct and free from error.

**Cited page(s):** 7

---

## H37 — Project Management lecture — multiple choice
**Planned topic:** Project Management Applications in Business Life for Engineers

**Question:** Which engineering application area involves upgrading machinery or redesigning workflows to improve production efficiency and reduce waste?

**Options:**
- Product Development
- Manufacturing Process Optimization
- Research and Development (R&D)
- IT and Software Engineering

**Marked answer:** Manufacturing Process Optimization

**Answer evidence (as given):** 3. Manufacturing Process Optimization • Engineers apply project management to improve production efficiency, reduce waste, and implement lean manufacturing techniques. • Projects often involve upgrading machinery or redesigning workflows.

**Cited page(s):** 7

---

## H38 — Project Management lecture — short answer
**Planned topic:** w3_Project management, risk management, change management and applications in business

**Question:** What are the core components of change management as outlined in the lecture?

**Marked answer:** Planning for Change, Communication, Training and Support, Implementation, and Sustainability.

**Answer evidence (as given):** Core Components of Change Management
Planning for Change
•Define the change clearly. •Assess readiness and impact. •Identify stakeholders.
Communication
•Share the vision and reasons for change. •Use clear, consistent messaging. •Address concerns and resistance.
Training and Support
•Provide necessary skills and knowledge. •O8er coaching and mentoring. •Ensure access to resources.
Implementation
•Execute the change plan. •Monitor progress. •Adjust strategies as needed.
Sustainability
•Reinforce new behaviors. •Celebrate successes. •Embed changes into culture and processes.

**Cited page(s):** 16

---

## H39 — Ethics lecture — short answer
**Planned topic:** w2 Ethical principles and standards used in engineering practices

**Question:** According to the lecture, fill in the missing term: "Saliha Karadayı Usta Ethical principles in engineering practices are _____ for ensuring that engineers conduct their work responsibly and with integrity."

**Marked answer:** essential

**Answer evidence (as given):** Saliha Karadayı Usta Ethical principles in engineering practices are essential for ensuring that engineers conduct their work responsibly and with integrity.

**Cited page(s):** 1

---

## H40 — Project Management lecture — short answer
**Planned topic:** Project Management Fundamentals

**Question:** What is the definition of a project according to the lecture?

**Marked answer:** A project is a temporary endeavor undertaken to create a unique product, service, or result.

**Answer evidence (as given):** A project is a temporary endeavor undertaken to create a unique product, service, or result.

**Cited page(s):** 2

---

## H41 — Project Management lecture — multiple choice
**Planned topic:** TÜBİTAK 2209 Project Programs for

**Question:** What is the maximum support amount for the TÜBİTAK 2209-A University Students Research Projects Support Program?

**Options:**
- 6,000 TL
- 9,000 TL
- 12,000 TL
- 15,000 TL

**Marked answer:** 9,000 TL

**Answer evidence (as given):** 2209-A: University Students Research Projects Support Program ... Maximum support amount: 9,000 TL.

**Cited page(s):** 9

---

## H42 — Project Management lecture — short answer
**Planned topic:** w3_Project management, risk management, change management and applications in business

**Question:** According to the lecture title slide, who is the instructor for the course covering project management, risk management, and change management?

**Marked answer:** Assoc. Prof. Dr. Saliha Karadayı Usta

**Answer evidence (as given):** Assoc. Prof. Dr. Saliha Karadayı Usta

**Cited page(s):** 1

---

## H43 — Ethics lecture — multiple choice
**Planned topic:** Respect for Life, Law, and the Public Good

**Question:** What duty do engineers have regarding the public, according to the lecture?

**Options:**
- To prioritize the health, safety, and welfare of the public.
- To maximize profitability for corporate stakeholders above all else.
- To strictly follow company guidelines while ignoring environmental impacts.
- To prioritize speed and cost-reduction in every project.

**Marked answer:** To prioritize the health, safety, and welfare of the public.

**Answer evidence (as given):** Engineers have a duty to prioritize the health, safety, and welfare of the public.

**Cited page(s):** 4

---

## H44 — Project Management lecture — short answer
**Planned topic:** w3_Project management, risk management, change management and applications in business

**Question:** According to the introduction of the lecture material, who is the instructor for the course covering project management, risk management, and change management?

**Marked answer:** Assoc. Prof. Dr. Saliha Karadayı Usta

**Answer evidence (as given):** Assoc. Prof. Dr. Saliha Karadayı Usta

**Cited page(s):** 1

---

## H45 — Project Management lecture — multiple choice
**Planned topic:** TÜBİTAK 2209 Project Programs for

**Question:** According to the lecture, which term completes the statement? "This program supports research projects _____ by undergraduate students under the guidance of an academic advisor."

**Options:**
- delivered
- desired
- prepared
- required

**Marked answer:** prepared

**Answer evidence (as given):** This program supports research projects prepared by undergraduate students under the guidance of an academic advisor.

**Cited page(s):** 9

---

## H46 — Ethics lecture — multiple choice
**Planned topic:** Respect for Life, Law, and the Public Good

**Question:** What is a primary duty of engineers regarding Respect for Life, Law, and the Public Good?

**Options:**
- Prioritize the health, safety, and welfare of the public
- Maximize corporate profit margins above all else
- Focus exclusively on internal company regulations
- Design solutions that ignore environmental impacts

**Marked answer:** Prioritize the health, safety, and welfare of the public

**Answer evidence (as given):** Engineers have a duty to prioritize the health, safety, and welfare of the public.

**Cited page(s):** 4

---

## H47 — Ethics lecture — multiple choice
**Planned topic:** Accuracy vs. Rigour

**Question:** How is 'Rigour' defined in the comparison between accuracy and rigour?

**Options:**
- The degree to which results or statements are correct and free from error
- The thoroughness, consistency, and strictness in applying methods or standards
- Getting the right answer
- A survey result that correctly reflects the population

**Marked answer:** The thoroughness, consistency, and strictness in applying methods or standards

**Answer evidence (as given):** Rigour: The thoroughness, consistency, and strictness in applying methods or standards.

**Cited page(s):** 7

---

## H48 — Project Management lecture — multiple choice
**Planned topic:** What is the PMP Certification?

**Question:** How many total questions are included in the PMP exam?

**Options:**
- 150 questions
- 180 questions
- 200 questions
- 220 questions

**Marked answer:** 180 questions

**Answer evidence (as given):** 180 questions

**Cited page(s):** 8

---

## H49 — Project Management lecture — multiple choice
**Planned topic:** Project Management Applications in Business Life for Engineers

**Question:** In the context of project management applications for engineers, which of the following tools or methods is associated with Manufacturing Process Optimization?

**Options:**
- Scrum or Kanban models
- Lean manufacturing techniques
- Waterfall model development
- Agile methodologies for software

**Marked answer:** Lean manufacturing techniques

**Answer evidence (as given):** lean manufacturing techniques

**Cited page(s):** 7

---
