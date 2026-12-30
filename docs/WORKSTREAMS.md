# ARENA Workstreams

Workstreams are persistent areas of responsibility across the P1–P12 engineering roadmap. They are not additional numbered phases and do not replace milestones.

## A — Engineering and Architecture
**Purpose:** Maintain a reliable, understandable simulation and agent platform.
- Maintain simulation, agent, policy, intelligence, evolution, analytics, and visualisation components.
- Keep interfaces and responsibilities understandable.
- Inspect architecture before refactoring.
- Add tests for changed behaviour.
- Address coupling or duplication when evidence supports doing so.

Outputs: tested implementation, reviewed diffs, architecture decisions when needed, meaningful commits.

## B — Reproducible Experimentation
**Purpose:** Make experiments repeatable and results traceable.
- Record configurations and random seeds.
- Separate training from evaluation.
- Preserve checkpoint identity and code revision.
- Record metrics and raw outputs.
- Document commands and dependencies.
- Make analysis reproducible.

Outputs: configurations, metadata, runner/analysis scripts, output records, provenance. Build incrementally; do not create a large generic framework before experiments require it.

## C — Environment Development
**Purpose:** Maintain a reference environment and introduce controlled variations.

The existing resource-foraging world is the initial reference setting. Progressively document its contract: world geometry and boundaries; observations; action space and availability; resource rules; energy and lifecycle rules; episode start, termination, and reset; random seed handling; reward and fitness; evaluation metrics.

Potential controlled variations include resource density/distribution, population, and episode duration. Each variation needs a purpose and a recorded configuration. Avoid changing several factors at once when attributing an effect.

## D — Comparative Evaluation
**Purpose:** Compare policies and intelligence mechanisms under fair, documented conditions.

Candidates include rule-based, imitation-learned, tabular RL, and evolutionary/neuroevolutionary controllers where checkpoint and evaluation support can be verified.

Fairness requirements:
- document observation and action spaces;
- match scenarios where appropriate;
- make training budgets explicit;
- separate training and evaluation;
- use multiple seeds and report variability;
- identify checkpoint versions;
- select metrics based on the question;
- report when a simpler baseline wins.

Running methods in the same simulation does not automatically make a comparison fair. Differences in training exposure, information, action constraints, and evaluation budget matter.

## E — Scientific Research and Analysis
**Purpose:** Turn implementation and experiments into defensible knowledge.
- Formulate research questions and testable hypotheses.
- Identify variables, controls, and expected observations.
- Analyse metrics and uncertainty.
- Separate observation from interpretation.
- Document limitations and alternative explanations.
- Identify follow-up questions and engineering requirements.

Outputs: research records, analyses, findings with limitations, justified next investigations.

## Interaction
1. Research identifies a question or uncertainty.
2. Environment and engineering work establish whether it can be tested.
3. Reproducibility work records configuration and execution.
4. Comparative evaluation runs the comparison.
5. Analysis interprets results and limitations.
6. Findings identify the next question or engineering requirement.

Not every small engineering milestone needs a major experiment. Substantial intelligence capabilities should eventually be evaluated rather than treated as successful merely because they were implemented.

## Relationship to phases
| Existing phases | Main workstream emphasis |
|---|---|
| P1–P3 simulation, agents, resources | A, C |
| P4 analytics | A, D, E |
| P5 lifecycle | A, C, D |
| P6 evolution | A, D, E |
| P7 neuroevolution | A, B, D, E |
| P8 learning systems | A, B, D, E |
| P9 multi-agent | A, C, D, E |
| P10 swarm | A, C, D, E |
| P11 advanced environments | A, C, D, E |
| P12 research platform | A, B, C, D, E |

This indicates emphasis, not exclusive ownership.

## Combined workflow
**Concept → plan → small implementation → tests → experiment (when justified) → observe → learning/research notes → diff review → commit/push.**

Research is not postponed until P12; reproducibility and evaluation improve incrementally from the current phase onward.
