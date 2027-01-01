# ARENA Experiment Register

This is an index of known experiment evidence, not a replacement for detailed run outputs. Status and limitations must remain explicit.

## R1 matched-policy evaluation status

The reference environment and evaluation protocol are documented. A common evaluator and runner now support the rule-based policy, the M83 Xavier imitation checkpoint, and all five M87 Q-learning checkpoints on 50 shared single-agent scenarios. The evaluator records per-episode metrics, paired resource differences, checkpoint hashes, and frozen-policy integrity checks. The runner also records the local Python/platform and installed dependency versions.

The implementation and tests have passed GitHub Actions CI (768 tests and Ruff at the verified implementation revision). The local checkpoint files still need to be loaded by the runner, and the complete report has not yet been generated or reviewed. **No new matched-comparison findings are claimed.**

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
| M86 | Q-learning in fixed-step episodes | Five seeds × 100 episodes, one learning agent, three resources, 600 steps, dt 1/60; training JSON outputs written locally | Training is not frozen-policy evaluation; generated JSON ignored by Git |
| M87 | Q-table persistence and frozen-policy evaluation | Five versioned Q-table checkpoints; five-seed training rerun; 50 frozen evaluation episodes on matched seeded scenarios; per-seed metrics, action counts and integrity checks | Small evaluation set; scenarios use the same generator family; results vary substantially by training seed |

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

It writes per-seed JSON reports and an aggregate JSON summary under `results/q_learning_training/`. The current `.gitignore` excludes generated result files. Exact aggregate numbers for the original M86 run are not reproduced here because those generated outputs are not tracked. Do not infer or invent them.

## M87 — Q-table persistence and frozen-policy evaluation

### Question
Can a trained tabular Q-learning agent be saved, restored, and evaluated as a fixed policy without further learning or modification of its learned Q-table?

### Training and checkpoint creation
The M87 runner repeated the five-seed Q-learning training configuration and saved one JSON Q-table checkpoint per seed.

Configuration:
- Training seeds: 42, 123, 7, 99, 2026.
- Episodes: 100 per seed (500 total).
- One learning agent and three resources per episode.
- 600 simulation steps per episode.
- Fixed timestep: 1/60 second (10 simulated seconds).
- Epsilon: initial 1.0, minimum 0.05, decay rate 0.99.
- Each seed used a fresh learner and Q-table; its Q-table was carried across that seed's 100 episodes.

Reported training means:

| Training seed | Mean resources per episode | Mean reward per episode | Survival rate |
|---:|---:|---:|---:|
| 42 | 15.5133 | 25.5133 | 100% |
| 123 | 19.8250 | 29.8250 | 100% |
| 7 | 21.7000 | 31.7000 | 100% |
| 99 | 20.3850 | 30.3850 | 100% |
| 2026 | 20.0567 | 30.0567 | 100% |

The mean of the five seed-level resource averages was 19.496 resources per episode (sample standard deviation approximately 2.34 across the five seed-level means). These are training-period measurements, not frozen-policy evaluation results.

Checkpoint files were written to `checkpoints/q_learning/m87_q_learning_seed_{seed}.json`. Training reports were written under `results/q_learning_training/m87_checkpoint_run/`.

### Frozen-policy evaluation design
- Loaded each of the five saved Q-table checkpoints.
- Evaluated each checkpoint for 10 episodes (50 evaluation episodes total).
- Used one agent, three resources, 600 steps, and fixed dt 1/60 second per episode.
- Used evaluation scenario seed 2027 for every checkpoint so each policy received the same generated starting scenarios.
- Selected actions greedily from the learned Q-values, with deterministic tie-breaking.
- Did not perform Q-learning updates or exploration during evaluation.
- Recorded resource collection, reward, survival, energy, action counts, and encountered-state coverage.
- Checked that each Q-table and learner RNG state were unchanged by evaluation.

### Frozen evaluation results

| Training seed | Mean resources per episode | Mean reward per episode | Survival rate |
|---:|---:|---:|---:|
| 42 | 0.0000 | 10.0000 | 100% |
| 123 | 0.0000 | 10.0000 | 100% |
| 7 | 35.9000 | 45.9000 | 100% |
| 99 | 9.3833 | 19.3833 | 100% |
| 2026 | 13.3167 | 23.3167 | 100% |

The mean of the five seed-level evaluation resource averages was 11.72 resources per episode. Every policy survived all ten-second evaluation episodes.

### Observations
- Evaluation performance varied substantially across the five independently trained policies.
- Seed 7 selected SEEK_RESOURCE on all 6,000 evaluation steps and had the highest mean resource collection.
- Seed 123 selected IDLE on 5,713 of 6,000 steps (about 95.2%) and collected no resources.
- Seed 42 selected IDLE on 4,454 of 6,000 steps (about 74.2%) and collected no resources.
- Seed 99 selected IDLE on 3,883 of 6,000 steps (about 64.7%).
- Seed 2026 selected SEEK_RESOURCE on 3,447 steps and IDLE on 2,553 steps.
- AVOID_AGENT was unavailable in this single-agent evaluation configuration.
- Each saved checkpoint contained four encountered state entries (16 state-action values). The evaluator reported zero previously unseen states encountered. This does not mean the policy covered the full theoretical 36-state space.
- For Seeds 42 and 123, the mean reward was 10 despite zero resource collection. The reward calculation includes survival-time reward, so surviving the full ten-second episode can produce reward without collecting resources.

### Interpretation and limitations
These observations show that the five trained policies developed different action preferences and had inconsistent resource-acquisition performance when evaluated greedily. Training-period resource averages did not by themselves establish frozen-policy performance.

The evaluation used new seeded random scenarios from the same scenario-generation function used in training. It did not test entirely unseen scenario families or controlled environmental disturbances. The evaluation also used a short ten-second horizon, one agent, three resources, five training seeds, and ten episodes per policy. The results do not establish general Q-learning performance, robust generalisation, or superiority over other policy types.

The Q-table and learner RNG integrity checks passed for all five evaluations. The local full test suite and Ruff checks passed, and the GitHub Actions quality-check workflow for PR #2 completed successfully.

### M87 output locations
- Checkpoints: `checkpoints/q_learning/`
- Training reports: `results/q_learning_training/m87_checkpoint_run/`
- Frozen evaluation reports: `results/q_learning_policy_evaluation/m87_frozen_evaluation/`

Generated checkpoints and JSON reports are excluded by the repository's current `.gitignore` rules and were not committed. The summary measurements above are recorded here; the local raw episode reports remain the detailed run evidence.

## Next evidence priorities
1. Verify that the local Xavier imitation checkpoint and all five M87 Q-learning checkpoints load successfully, preserving their recorded SHA-256 identities.
2. Reproduce the historical M83 and M87 baselines where required by the research sequence.
3. Run and review the new matched comparison: seven frozen policy instances across the same 50 scenarios (350 policy–scenario episodes).
4. Analyse paired resource differences and variability across scenario seeds and Q-learning training seeds.
5. Investigate the action preferences and failure modes visible in the verified results.
6. Design held-out evaluation and controlled environmental variations only after the reference comparison is reproducible.
7. Trace each reported result to its configuration, code revision, dependency environment, and checkpoint identity.

Add rows only when an experiment has a defined question/design and identifiable execution record. Distinguish planned experiments from completed ones.
