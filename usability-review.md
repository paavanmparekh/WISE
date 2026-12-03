# WISE usability review

## Scope

Evaluation, active-watermark selection, and the transition to Compare. This is an implementation-focused heuristic review, not a completed participant usability study. Reference: [Nielsen's ten usability heuristics](https://www.nngroup.com/articles/ten-usability-heuristics/).

| Heuristic | Applied in WISE | What to verify |
| --- | --- | --- |
| 1. Visibility of system status | Selected watermark and property are explicit. Text/check indicators show completed tests. Running progress and a checking state appear during requests. | Participants can identify the active scheme and whether a test finished. |
| 2. Match with the real world | Property tabs retain domain terms; content headings explain them as watermark detection, false alarms, quality impact, and detection after attacks. Detector input has its own optional original-prompt field rather than silently borrowing the generation panel's prompt. | Researchers understand what each metric measures and which input the detector uses. |
| 3. User control and freedom | Tests can be visited in any order. Next/previous actions name their destination. Save is distinct from continuing to Compare. | Participants can leave an unfinished test and return without losing saved results. Job cancellation remains a separate future capability. |
| 4. Consistency and standards | Evaluate uses Compare's segmented-selector pattern for both properties and active watermarks. Save experiment has one label and one location at the bottom. | No new interaction needs to be learned when moving between Evaluate and Compare. |
| 5. Error prevention | Empty detector submissions and empty attack suites cannot run. Source choices for generated text are unavailable until a pair exists. Edited text invalidates previous detector decisions. | No result is mistaken for a decision on different text. |
| 6. Recognition rather than recall | Completion indicators, current scheme, sample counts, context, and comparison readiness remain visible. A single-scheme study explains why Compare is unavailable. | Participants know the next useful action without remembering another page. |
| 7. Flexibility and efficiency | Direct property selection, named next/previous navigation, and Arrow/Home/End focus movement coexist. Paginated evidence supports large runs. | Keyboard and mouse users can reach the same functions; selection does not start a test automatically. |
| 8. Aesthetic and minimalist design | Removed numbered test cards, duplicate test headings, repeated response counts, and repeated Finish buttons. Method details remain collapsed. | Participants find the run action and key results without scanning irrelevant text. |
| 9. Error recognition and recovery | Evaluation/Test Bench errors remain inline near the task and explain retry. Input text is preserved. | A simulated service failure can be understood and retried without re-entering text. |
| 10. Help and documentation | Method details explain the active test on demand. Readiness text explains missing prerequisites; input limits remain beside fields. | Participants can answer a method question without leaving the task. |

## Suggested participant study (not yet conducted)

- Recruit representative model developers/researchers, including people new to WISE; record prior watermarking experience.
- Tasks: identify the active scheme; run soundness; inspect one false alarm; switch schemes; select robustness attacks and inspect changed text; recover from a simulated detector error; compare two schemes; save without completing every test.
- Include a small workload and a 100–499-prompt workload. Use prepared evaluation artifacts for interaction tasks so model latency does not dominate the usability measurement; record latency separately.
- Observe completion without assistance, wrong-scheme actions, navigation detours, recovery success, and whether participants correctly interpret denominators and uncertainty. Collect a short ease rating and an open-ended explanation after each task.
- Counterbalance task/scheme order. Report observed issues and sample characteristics; do not claim that a heuristic pass proves usability or that a small sample establishes population performance.

## Remaining risks

- No participant study has yet established that the new design is easier to use.
- Detector thresholds are not calibrated to a common false-positive rate; Compare remains descriptive.
- Running model jobs cannot yet be cancelled from the UI. Permanent experiment deletion has confirmation, not undo.
- Authentication and production key management remain outside this local implementation.

## Product-polish follow-up

- Replaced the mint/teal theme with neutral gray surfaces, dark text, blue actions, and semantic status colors. Visual references: the official MLflow Tracking UI and Hugging Face model catalog.
- Removed redundant selection badges and development-oriented text. Operational states (running, failed, completed) and scientific limitations remain visible where relevant.
- Save experiment now saves incomplete generation and evaluation, including when a newly active scheme has no responses. Inline save errors support retry without implying success or discarding data.
- The account menu reports local storage only; unimplemented sign-in actions are not exposed as working features.
