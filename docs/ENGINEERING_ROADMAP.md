# ARENA Engineering Roadmap

This preserves the existing P1–P12 engineering sequence. The roadmap is not restarted, renumbered, or replaced by research workstreams.

## Current position
- Latest recorded milestone: **M87 — Persist and Evaluate Tabular Q-Learning Policies**.
- Current phase: **P8 — Neural Networks and Learning Systems**.
- P1–P7 are complete according to the existing milestone history.
- P8 is in progress.
- The next engineering milestone is deliberately **not assigned**. It follows inspection of implementation, tests, experimental baseline, and research priorities.

## Phase status
| Phase | Focus | Status |
|---|---|---|
| P1 | Simulation Engine | Complete |
| P2 | Agents and Decision-Making | Complete |
| P3 | Resource Systems | Complete |
| P4 | Analytics Foundation | Complete through M43 |
| P5 | Artificial-Life Lifecycle | Complete through M50 |
| P6 | Evolutionary Foundations | Complete through M57 |
| P7 | Neuroevolution | Complete through M67 |
| P8 | Neural Networks and Learning Systems | In progress; latest M87 |
| P9 | Multi-Agent Intelligence | Planned |
| P10 | Swarm Intelligence | Planned |
| P11 | Advanced Artificial-Life Environments | Planned |
| P12 | Research and Experimentation Platform | Planned |

## Phase summaries

### P1 — Simulation Engine
Established world and simulation foundations, including spatial primitives, world bounds, fixed-step updates, and application/rendering loop.

### P2 — Agents and Decision-Making
Introduced agent state, perception, action/decision representations, policy interfaces, and rule-based decisions.

### P3 — Resource Systems
Introduced resource entities, placement/spawning, collection, depletion, and regeneration.

### P4 — Analytics Foundation (through M43)
Added population and resource analytics and associated simulation measurements.

### P5 — Artificial-Life Lifecycle (M44–M50)
Added energy-limited survival, energy accounting, age/lifespan, death handling and archival, population updates, reproduction, and integration/edge-case coverage.

### P6 — Evolutionary Foundations (M51–M57)
Added generation fitness evaluation, ranked and tournament selection, selection/reproduction integration, generation-cycle orchestration, simulation-level seeding, and selection-strategy comparisons through simulation episodes.

### P7 — Neuroevolution (M58–M67)
Connected evolutionary mechanisms to neural controllers through genome encoding/decoding, seeded parameter mutation, and neural-network policy integration. The implemented genome represents parameters for a fixed architecture; this is not topology evolution.

### P8 — Neural Networks and Learning Systems (M68–M87)

P8 now includes supervised learning, imitation learning, and tabular reinforcement learning.

#### P8A — Neural networks and supervised/imitation learning (M68–M83)
- M68–M75: MSE loss and gradients, output/hidden-layer backpropagation, gradient descent, training steps, epoch training, and evaluation.
- M76–M79: reproducible supervised dataset generation, controlled experiments, evaluation-loss tracking, and learning-curve visualisation.
- M80–M81: learning-rate comparison and multi-seed robustness analysis.
- M82: agent-policy imitation dataset and training investigations, including class weighting and Xavier initialisation.
- M83: multi-seed in-simulation evaluation of a fixed Xavier imitation checkpoint against the rule-based teacher.

M83 is limited to tested short-horizon matched scenarios and five seed groups. It does not establish broad generalisation or universal neural-policy superiority.

#### P8B — Reinforcement-learning foundations (M84–M87)
- M84: define the reinforcement-learning transition model.
- M85: implement tabular Q-learning and epsilon-greedy exploration.
- M86: integrate tabular Q-learning with fixed-step simulation episodes.
- M87: add versioned JSON persistence for learned Q-tables, restore trained learners, implement read-only Q-table lookup and deterministic greedy action selection, and evaluate frozen policies without further learning.

The current implementation is **tabular Q-learning**, not DQN. The M86/M87 training configuration uses five seeds, 100 episodes per seed, one learning agent, three resources, 600 steps per episode, and fixed dt 1/60 second. M87 adds saved checkpoints and a separate frozen-policy evaluation; training records and frozen evaluation results are distinct evidence.

M87's frozen evaluation ran ten episodes for each of the five saved policies using the same seeded scenario set. All policies survived the ten-second episodes, but resource collection varied substantially by training seed. The evaluation confirmed that neither the Q-tables nor the learner random-number-generator states changed. These results are preliminary and do not establish generalisation to unseen scenario families or robustness to environmental disturbances.

#### Remaining P8 possibilities
Recurrent networks (RNN/LSTM/GRU), attention/Transformers, and world models have been possible future tracks. They are not current implementation claims or automatic next steps. DQN is not implemented by the tabular Q-learning work. Any continuation must be justified by learning objectives and research requirements.

### P9 — Multi-Agent Intelligence
Planned investigation of interactions between multiple decision-making agents, including competition and cooperation where justified.

### P10 — Swarm Intelligence
Planned investigation of collective and distributed behaviour emerging from interacting agents.

### P11 — Advanced Artificial-Life Environments
Planned development of more complex or varied environments with controlled changes that support meaningful evaluation.

### P12 — Research and Experimentation Platform
Planned consolidation of experiment management, reproducibility, evaluation, analysis, and research outputs. These practices should improve incrementally before P12.

## Milestone governance
- Preserve existing milestone numbers and historical descriptions.
- Do not restart P5 or any completed phase.
- Do not invent the next milestone before inspecting the repository and experimental baseline.
- Each milestone follows concept, plan, small implementation, tests, observations/learning notes, diff review, and meaningful commit.
- Do not claim tests passed without actual output.
- Keep implementation, test coverage, experiment evidence, and hypotheses distinct.
- Commit convention: `Phase N - Milestone NN: [verified title]`.
