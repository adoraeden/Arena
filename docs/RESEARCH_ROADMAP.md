# ARENA Research Roadmap

## Current research progress
- Current research stage: **R1 — Define Reference Environment and Evaluation Protocol** (in progress).
- The source-backed environment contract is recorded in [`REFERENCE_ENVIRONMENT.md`](REFERENCE_ENVIRONMENT.md).
- The baseline reproduction and matched policy evaluation design is recorded in [`BASELINE_EVALUATION_PROTOCOL.md`](BASELINE_EVALUATION_PROTOCOL.md).
- M87 established Q-table persistence and frozen-policy evaluation for tabular Q-learning. The common matched-policy evaluator, checkpoint validation, and artifact-integrity tests are implemented and CI-verified. R1 remains in progress pending local verification of the six trained checkpoints and review of a complete execution report.

## 1. Research direction
The current working umbrella is **adaptive decision-making under changing environmental conditions**. This is a provisional organising direction, not a claim of novelty or a commitment to a real-world application. The initial setting is ARENA's existing abstract resource-foraging environment.

## 2. Research objectives
1. Understand how different agent decision-making approaches behave under the same controlled conditions.
2. Evaluate how learning and adaptation mechanisms perform across repeated trials.
3. Investigate how performance changes when selected environmental conditions vary.
4. Identify limitations, failure modes, and trade-offs, not only aggregate success.
5. Build reproducible experiments that can support future research outputs.

## 3. Strategy
Start with capabilities already implemented. Do not add algorithms simply to make the roadmap look more advanced.

First establish whether existing policies can be compared fairly and whether evaluation can be reproduced. The initial eligible candidates are the rule-based policy, the fixed Xavier imitation checkpoint evaluated in M83, and all five tabular Q-learning checkpoints from M87. The written protocol separates exact reproduction of historical M83/M87 setups from a new matched, single-agent comparison.

Do not assume these methods have equivalent training exposure, checkpoint support, or evaluation maturity. The class-weighted imitation variant and evolutionary/neuroevolutionary controllers remain excluded until their checkpoint provenance and frozen-evaluation paths are verified.

## 4. Initial investigation candidate: policy generalisation and robustness
A promising first investigation is to test how existing policies perform under familiar versus controlled, held-out changes to the resource-foraging environment.

Potential variables:
- resource density;
- resource spatial distribution;
- agent population;
- episode duration;
- selected combinations of constraints.

These are candidates, not a fixed design. Select one or a small number after auditing environment and scenario-generation code.

Questions:
- How does each policy perform in the reference environment?
- How does performance change when one environmental factor varies?
- Are differences consistent across random seeds?
- Which behaviours or conditions explain failure?
- Does a policy retain performance outside the setting in which it was trained or tuned?

Before running the investigation, verify policies can be loaded/frozen, environments reset reproducibly, scenarios matched, and evaluation does not continue training the policy.

## 5. Comparative evaluation principles
- Specify the reference environment.
- Record observations, actions, reward, resource rules, lifecycle rules, and episode boundaries.
- Match scenarios across policies where possible.
- Separate training and evaluation.
- Freeze policies during evaluation unless online learning/adaptation is the subject.
- Use multiple seeds and report variability.
- Record episodes and unit of analysis.
- Choose metrics based on the question.
- Include simple baselines.
- Report uncertainty, limitations, and cases where a method loses.

## 6. Candidate future areas
Possible directions, not commitments:
- policy generalisation across controlled environment variations;
- adaptation after environmental change;
- model capacity and controller complexity;
- energy, survival, resource efficiency, and computational-cost trade-offs;
- evolutionary adaptation and selection pressure;
- multi-agent competition/cooperation;
- collective and swarm behaviour.

Select a direction only when the platform can test it credibly and the question adds value.

## 7. Research progression
| Stage | Focus | Exit condition |
|---|---|---|
| R0 | Audit current capabilities and evidence | Known policy interfaces, checkpoints, environment controls, metrics, and gaps |
| R1 | Define reference environment and evaluation protocol | Written environment contract and reproducible baseline procedure |
| R2 | Reproduce current baselines | Repeated runs with recorded seeds, configuration, and outputs |
| R3 | Controlled policy comparison | Fair comparison with explicit training/evaluation boundaries |
| R4 | Controlled environment variation | Evidence about robustness/generalisation within tested variations |
| R5 | Analyse limitations and follow-up | Findings, alternative explanations, justified next investigation |
| R6 | Extend platform where needed | Engineering changes motivated by research requirements |

These stages are not engineering phase numbers and do not replace P1–P12.

## 8. What is not decided
No specific application domain, algorithm superiority claim, immediate new algorithm, or final publication/novelty claim has been committed. DQN, recurrent networks, Transformers, and world models are not automatically the next implementation. Decisions require evidence and deliberate review.
