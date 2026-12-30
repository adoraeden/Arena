# ARENA Experiment Register

This is an index of known experiment evidence, not a replacement for detailed run outputs. Status and limitations must remain explicit.

## Experiment index
| Milestone | Investigation | Evidence / output | Important limitation |
|---|---|---|---|
| M77–M79 | Supervised learning and learning curves | 2–16–1 NumPy network; synthetic nonlinear target; training/evaluation loss and visualisation | Mathematical function approximation, not agent behaviour |
| M80 | Learning-rate comparison | Four learning rates in a controlled supervised setup; report/plot tracked in `results/` | Single-seed comparison; not a universal optimum |
| M81 | Multi-seed learning-rate robustness | Five seeds × four rates = 20 runs; mean evaluation loss lowest at 0.1 in this tested setup | Five selected seeds; specific to this task/configuration |
| M82 | Agent-policy imitation learning | Rule-based demonstrations; 50,400 training and 25,200 evaluation examples; 11 inputs/four actions; class-weighting and Xavier investigations | Split from generated scenario families; not unseen-environment generalisation |
| M83 | In-simulation imitation-policy evaluation | Fixed Xavier 11–16–4 checkpoint vs rule-based teacher; five seed groups, ten episodes per seed per policy, five agents/three resources, ten-second episodes | Short horizon/small seed count; not universal superiority or unseen-family generalisation |
| M84 | RL transition model | Transition/reward model defined | Definition alone does not establish effective learning |
| M85 | Tabular Q-learning | Q-table and epsilon-greedy exploration implemented | Implementation milestone; performance needs evaluation beyond training traces |
| M86 | Q-learning in fixed-step episodes | Five seeds × 100 episodes, one learning agent, three resources, 600 steps, dt 1/60; JSON outputs written locally | Training is not frozen-policy held-out evaluation; generated JSON ignored by Git |

## M81 reported result
For the five tested seeds, learning rate 0.1 had the lowest mean evaluation loss (0.000079) among the four tested rates. This applies to the specified 2–16–1 supervised task and selected seeds, not universally.

Detailed report: `results/learning_rate_robustness.md`.

## M82–M83 reported evidence
M82 trained an 11–16–4 network to imitate the existing rule-based policy using 50,400 training and 25,200 evaluation examples. Xavier initialisation improved raw evaluation accuracy and resolved the raw IDLE prediction failure in that particular held-out split. This was one seeded investigation and did not test entirely new environment families.

M83 evaluated the fixed Xavier checkpoint in matched short simulation episodes. Reported resources collected per agent were 21.65 ± 2.24 for the rule-based teacher and 27.76 ± 3.70 for the imitation policy; standard deviations describe the five seed-level means. Both policies had 100% survival in those ten-second episodes. This is preliminary evidence bounded by a small number of seeds and a short evaluation horizon.

## M86 execution specification
The checked-in runner `scripts/run_q_learning_experiment.py` specifies:
- seeds: 42, 123, 7, 99, 2026;
- 100 episodes per seed;
- one agent per episode;
- three resources per episode;
- 600 steps per episode;
- fixed timestep: 1/60 second;
- epsilon schedule: initial 1.0, minimum 0.05, decay 0.99.

It writes per-seed JSON reports and an aggregate JSON summary under `results/q_learning_training/`. The current `.gitignore` excludes generated result files. Exact aggregate numbers are not reproduced here because the tracked repository does not contain those generated JSON outputs. Do not infer or invent them.

## Next evidence priorities
1. Reproduce existing baseline runs from the current code revision where feasible.
2. Verify which policy checkpoints can be loaded and frozen for evaluation.
3. Define the reference environment and evaluation protocol.
4. Design held-out evaluation for tabular Q-learning rather than relying only on training reward.
5. Compare policies under matched conditions and repeated seeds.
6. Trace each reported result to its configuration and code revision.

Add rows only when an experiment has a defined question/design and identifiable execution record. Distinguish planned experiments from completed ones.
