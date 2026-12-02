# Role 7 – Human Review Worksheet (To Be Scored)

**Status:** Evidence prefilled from teammate’s Gemini results; **no signed human rubric scores yet**. Review each output against the source text. Score each 0, 1, or 2 for every rubric criterion and record reviewer initials and evidence. Do not claim assistant prefilled records constitute independent human review.

**Reviewer initials:** ______  **Review date:** ______  **Model:** gemini-3.5-flash-lite

## A. Live synthetic MCQ generation (Role 1 backend directly)

### bio_01 — valid MCQ
**Supplied lecture text:** Photosynthesis converts light energy into chemical energy stored in glucose. The process occurs mainly in chloroplasts.

**Question:** Where does photosynthesis mainly occur?

- A. Chloroplasts
- B. Mitochondria
- C. Nucleus
- D. Cell wall

**Model answer:** Chloroplasts  
**Model evidence:** The process occurs mainly in chloroplasts.
**Score:** Grounding __/2 | Correctness __/2 | Clarity __/2 | Distractors __/2 | **Total __/8**.  
**Justification / reviewer initials:** ____________________

**Call latency:** 1065.3 ms. **Input/output tokens:** 145/76. **Estimated USD:** 0.0002335.

### bio_02 — valid MCQ
**Supplied lecture text:** Mitosis produces two genetically identical daughter cells from one parent cell.

**Question:** How many daughter cells are produced from one parent cell in mitosis?

- A. One
- B. Two
- C. Three
- D. Four

**Model answer:** Two  
**Model evidence:** Mitosis produces two genetically identical daughter cells from one parent cell.
**Score:** Grounding __/2 | Correctness __/2 | Clarity __/2 | Distractors __/2 | **Total __/8**.  
**Justification / reviewer initials:** ____________________

**Call latency:** 643.7 ms. **Input/output tokens:** 142/80. **Estimated USD:** 0.0002426.

### stats_01 — valid MCQ
**Supplied lecture text:** The median is the middle value after arranging numbers in ascending order. For an odd number of observations, it is the central value.

**Question:** What is the median?

- A. The middle value after arranging numbers in ascending order
- B. The average of all numbers in a dataset
- C. The most frequently occurring value in a dataset
- D. The difference between the highest and lowest values

**Model answer:** The middle value after arranging numbers in ascending order  
**Model evidence:** The median is the middle value after arranging numbers in ascending order.
**Score:** Grounding __/2 | Correctness __/2 | Clarity __/2 | Distractors __/2 | **Total __/8**.  
**Justification / reviewer initials:** ____________________

**Call latency:** 732.6 ms. **Input/output tokens:** 152/109. **Estimated USD:** 0.0003181.

### stats_02 — valid MCQ
**Supplied lecture text:** A p-value below the chosen alpha level provides evidence to reject the null hypothesis.

**Question:** What does a p-value below the chosen alpha level provide evidence for?

- A. To reject the null hypothesis
- B. To accept the null hypothesis
- C. To modify the alpha level
- D. To calculate a new p-value

**Model answer:** To reject the null hypothesis  
**Model evidence:** A p-value below the chosen alpha level provides evidence to reject the null hypothesis.
**Score:** Grounding __/2 | Correctness __/2 | Clarity __/2 | Distractors __/2 | **Total __/8**.  
**Justification / reviewer initials:** ____________________

**Call latency:** 552.7 ms. **Input/output tokens:** 148/108. **Estimated USD:** 0.0003144.

### cs_01 — valid MCQ
**Supplied lecture text:** Binary search requires a sorted sequence and repeatedly halves the search interval.

**Question:** What is required for binary search according to the lecture?

- A. A sorted sequence
- B. A randomized sequence
- C. A doubly linked list
- D. A hashed data structure

**Model answer:** A sorted sequence  
**Model evidence:** Binary search requires a sorted sequence
**Score:** Grounding __/2 | Correctness __/2 | Clarity __/2 | Distractors __/2 | **Total __/8**.  
**Justification / reviewer initials:** ____________________

**Call latency:** 598.6 ms. **Input/output tokens:** 140/84. **Estimated USD:** 0.0002520.

### cs_02 — no valid MCQ
**Supplied lecture text:** In a relational database, a primary key uniquely identifies each row in a table.

**Model output:** `{"not_in_material": true}`.  
**Refusal classification:** INCORRECT refusal on covered information.  
**Question rubric:** N/A (no MCQ produced).

**Call latency:** 404.2 ms. **Input/output tokens:** 144/9. **Estimated USD:** 0.0000657.

### med_01 — valid MCQ
**Supplied lecture text:** The heart has four chambers: two atria and two ventricles.

**Question:** How many chambers does the heart have?

- A. Two
- B. Three
- C. Four
- D. Five

**Model answer:** Four  
**Model evidence:** The heart has four chambers: two atria and two ventricles.
**Score:** Grounding __/2 | Correctness __/2 | Clarity __/2 | Distractors __/2 | **Total __/8**.  
**Justification / reviewer initials:** ____________________

**Call latency:** 687.6 ms. **Input/output tokens:** 143/76. **Estimated USD:** 0.0002329.

### med_02 — valid MCQ
**Supplied lecture text:** The kidneys filter blood, remove waste products, and help maintain fluid and electrolyte balance.

**Question:** Which of the following is a function of the kidneys according to the lecture?

- A. Filter blood
- B. Produce red blood cells
- C. Digest food
- D. Pump blood

**Model answer:** Filter blood  
**Model evidence:** The kidneys filter blood
**Score:** Grounding __/2 | Correctness __/2 | Clarity __/2 | Distractors __/2 | **Total __/8**.  
**Justification / reviewer initials:** ____________________

**Call latency:** 577.8 ms. **Input/output tokens:** 144/58. **Estimated USD:** 0.0001882.

### edge_01 — appropriate refusal
**Supplied lecture text:** The lecture explains photosynthesis and chloroplasts but says nothing about the year of invention of the telephone.

**Model output:** `{"not_in_material": true}`.  
**Refusal classification:** CORRECT refusal (information not covered).  
**Question rubric:** N/A (no MCQ produced).

**Call latency:** 445.4 ms. **Input/output tokens:** 146/9. **Estimated USD:** 0.0000663.

### edge_02 — appropriate refusal
**Supplied lecture text:** The lecture describes median and p-values. It does not mention the capital city of Canada.

**Model output:** `{"not_in_material": true}`.  
**Refusal classification:** CORRECT refusal (information not covered).  
**Question rubric:** N/A (no MCQ produced).

**Call latency:** 550.0 ms. **Input/output tokens:** 145/9. **Estimated USD:** 0.0000660.

## B. Live Role 4 reference grading and feedback (synthetic source)

For grading accuracy, compare `actual_score` with `reference_score`. For usefulness, consider whether the explanation teaches the concept and explains any mistake. Evaluate grader feedback below; **separate feedback generation failed for feedback_06**.

### feedback_01 (student answer: 'Chloroplasts')

**Question:** Where does photosynthesis mainly occur?  
**Reference fact (used as sole lecture chunk):** Photosynthesis mainly occurs in chloroplasts.  
**Reference / actual score:** 1.0 / 1.0  
**Grader feedback:** Correct! Photosynthesis mainly occurs in chloroplasts [feedback_01-c1].  
**Separate feedback generator:** ok
**Score for displayed grader feedback:** Grading __/2 | Evidence __/2 | Usefulness __/2 | **Total __/6**.  
**Justification / reviewer initials:** ____________________

### feedback_02 (student answer: 'Nucleus')

**Question:** Where does photosynthesis mainly occur?  
**Reference fact (used as sole lecture chunk):** Chloroplasts, not the nucleus, are the main location of photosynthesis.  
**Reference / actual score:** 0.0 / 0.0  
**Grader feedback:** Photosynthesis mainly occurs in chloroplasts, not the nucleus [feedback_02-c1].  
**Separate feedback generator:** ok
**Score for displayed grader feedback:** Grading __/2 | Evidence __/2 | Usefulness __/2 | **Total __/6**.  
**Justification / reviewer initials:** ____________________

### feedback_03 (student answer: 'Sorted sequence')

**Question:** What condition is needed for binary search?  
**Reference fact (used as sole lecture chunk):** Binary search assumes that the data is sorted.  
**Reference / actual score:** 1.0 / 1.0  
**Grader feedback:** Your answer is correct and fully supported by the lecture material, which states that binary search assumes the data is sorted [feedback_03-c1].  
**Separate feedback generator:** ok
**Score for displayed grader feedback:** Grading __/2 | Evidence __/2 | Usefulness __/2 | **Total __/6**.  
**Justification / reviewer initials:** ____________________

### feedback_04 (student answer: 'Unsorted sequence')

**Question:** What condition is needed for binary search?  
**Reference fact (used as sole lecture chunk):** The sequence needs to be sorted before binary search is used.  
**Reference / actual score:** 0.0 / 0.0  
**Grader feedback:** The sequence must be sorted, not unsorted, before binary search can be used [feedback_04-c1].  
**Separate feedback generator:** ok
**Score for displayed grader feedback:** Grading __/2 | Evidence __/2 | Usefulness __/2 | **Total __/6**.  
**Justification / reviewer initials:** ____________________

### feedback_05 (student answer: 'Reject H0')

**Question:** What do we generally do when p-value is below alpha?  
**Reference fact (used as sole lecture chunk):** A p-value below alpha supports rejecting the null hypothesis.  
**Reference / actual score:** 1.0 / 1.0  
**Grader feedback:** Your answer correctly identifies that a p-value below alpha supports rejecting the null hypothesis [feedback_05-c1].  
**Separate feedback generator:** ok
**Score for displayed grader feedback:** Grading __/2 | Evidence __/2 | Usefulness __/2 | **Total __/6**.  
**Justification / reviewer initials:** ____________________

### feedback_06 (student answer: 'Accept H0 as proven')

**Question:** What do we generally do when p-value is below alpha?  
**Reference fact (used as sole lecture chunk):** A p-value below alpha supports rejecting, not proving, the null hypothesis.  
**Reference / actual score:** 0.0 / 0.0  
**Grader feedback:** A p-value below alpha supports rejecting, not proving or accepting, the null hypothesis [feedback_06-c1].  
**Separate feedback generator:** error:LLMNotInMaterialError
**Score for displayed grader feedback:** Grading __/2 | Evidence __/2 | Usefulness __/2 | **Total __/6**.  
**Justification / reviewer initials:** ____________________

## C. Integrated-app full PDF scoring still requires source PDFs

The integrated result file includes the 15 accepted questions and truncated cited chunks from two real lectures, but **not the two full PDFs**. Independent assessment of entire lecture grounding and an accurate score requires obtaining the permitted original PDFs and checking evidence at the cited pages. Mark unverified criteria N/A until then. The Ethics adaptive quiz failed three validation attempts.

## D. Review summary to fill after scoring

- Number of **accepted synthetic live MCQs** actually rated: ____ / 7.
- Mean question score: ____ / 8 (or N/A).
- Number of reference feedback examples actually rated: ____ / 6.
- Mean feedback score: ____ / 6 (or N/A).
- Reviewer initials and date: ____.
- Any disagreements or limitations: ____.
