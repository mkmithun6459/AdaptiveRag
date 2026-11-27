
# AdaptiveRAG Evaluation Protocol V1

## 1. Research Objective

Evaluate whether adaptive concept decomposition improves answer-critical concept coverage while maintaining relevance, atomicity, low redundancy and acceptable latency.

## 2. Research Question

Can adaptive concept decomposition identify missing answer-critical concepts more effectively than single-pass decomposition without introducing irrelevant or redundant concepts?

## 3. Evaluation Dimensions

1. Concept Coverage (Recall)
2. Concept Relevance (Precision)
3. F1 Score
4. Concept Atomicity
5. Concept Redundancy
6. Inference Latency

## 4. Scoring Rubric

### Reference Concept Coverage

- 1.0: Explicitly covered.
- 0.5: Partially covered.
- 0.0: Not covered.

### Generated Concept Relevance

- 1.0: Directly relevant and useful.
- 0.5: Partially relevant or supporting.
- 0.0: Irrelevant or unnecessary.

### Atomicity

- Atomic: Represents one independently assessable idea.
- Non-atomic: Combines multiple distinct ideas.

### Redundancy

- Redundant: Repeats information already represented.
- Non-redundant: Adds distinct information.

## 5. Metrics

Coverage = Sum of reference concept scores / Number of reference concepts.

Relevance Precision = Sum of relevance scores / Number of generated concepts.

F1 = 2 * Precision * Recall / (Precision + Recall).

Atomicity Rate = Atomic concepts / Total generated concepts.

Redundancy Rate = Redundant concepts / Total generated concepts.

Latency = Total inference time in seconds.

## 6. Dataset Design

Initial target: 30 questions.

Question categories:
- Definition: 5
- Explanation: 5
- Comparison: 5
- Process: 5
- Mechanism: 10

Use multiple computer science domains.

Keep the existing five questions as the development set.
Create a separate held-out evaluation set.

## 7. Annotation Guidelines

- Prepare reference concepts before inspecting model outputs.
- Use identical reference concepts for all system versions.
- Apply the same scoring rubric to every version.
- Evaluate generated concepts for relevance separately from coverage.
- Avoid giving credit for merely naming a component when the reference requires explaining its operation.
- Use one-to-one semantic matching wherever possible.
- Document disagreements and adjudication decisions.
- Preserve raw outputs and original annotations.

## 8. Experimental Controls

Keep the following consistent across versions:
- Benchmark questions.
- Reference concept definitions.
- Model name and version.
- Generation temperature.
- Evaluation criteria.
- Hardware environment where practical.

Record model settings, execution failures and latency.

## 9. Reporting

Report:
- Number of evaluated questions.
- Number of reference concepts.
- Coverage, precision and F1.
- Atomicity and redundancy.
- Average and median latency.
- Per-question results.
- Error analysis.
- Evaluation limitations.

Do not claim general performance improvements from a five-question experiment.

## 10. Current Experimental Status

V1: Single-pass decomposition.
V2: Two-pass decomposition with completeness audit.
V2.1: Evaluation-driven redesign — pending.

Existing V1 and V2 scores are provisional because annotations have not been independently validated.
