```text
   █████╗ ██████╗ ███████╗███╗   ██╗ █████╗
  ██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔══██╗
  ███████║██████╔╝█████╗  ██╔██╗ ██║███████║
  ██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██╔══██║
  ██║  ██║██║  ██║███████╗██║ ╚████║██║  ██║
  ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═══╝╚═╝  ╚═╝
```

# ARENA

### Adaptive Intelligence Research Laboratory

**An experimental platform for artificial life, autonomous agents, and evolving intelligence.**

`Python 3.12.10` · `NumPy` · `Pygame-CE` · `Pytest` · `Ruff` · `Git` · `Matplotlib (analysis, optional)`
**Phases 1–7 complete** · **Phase 8 current** · **Phase 8A in progress through M83** · **test suite passing** · **Ruff clean**
`adoraeden/ARENA` · CPU-first · no paid APIs

> Build artificial worlds. Introduce intelligent agents. Give them problems to solve. Then observe what happens.
> **Where artificial intelligence meets artificial life. Build. Experiment. Observe. Evolve.**

ARENA is a **research environment**, not just a simulation. Agents live in simulated worlds and can **survive, adapt, evolve, compete, cooperate, and decide**; the point is to study *what* emerges, *how* it emerges, and *why* one approach beats another. Visualization lets us **observe** — but **simulation + intelligence + analytics + experiments** are what make it research.

The project is also deliberately **from-scratch where it matters**: core neural-network mechanics (forward pass, MSE, gradients, backpropagation, gradient descent, training/evaluation loops) are implemented in **NumPy** so the math and computation are visible instead of hidden behind a high-level training framework.

---

## Architecture

```mermaid
flowchart LR
  E["Simulated Environment<br/>world · resources · boundaries · time"] --> P["Agent Perception<br/>11 normalized features"]
  P --> I["Intelligence<br/>rule-based · neural policy · evolution · planned: RL, memory, attention, world models"]
  I --> A["Actions + Simulation<br/>move · collect · survive · reproduce"]
  A --> E
  A --> AN["Analytics + Experiments<br/>fitness · generation stats · learning curves · controlled comparisons"]
  AN --> I
```

**Evolutionary foundations [Phase 6] → neuroevolution [Phase 7] → neural-network learning from scratch [Phase 8A, current]**

```mermaid
flowchart TD
  G[Initial population / policy / genome] --> R[Run simulation episode]
  R --> F[Compute fitness<br/>resources + survival]
  F --> S{Selection<br/>Ranked or Tournament}
  S --> C[Reproduce selected<br/>energy transfer now; genome inheritance + mutation in P7]
  C --> N[Next generation + stats]
  N --> R
```

## Under the hood (verified)

- **Perception.** `AgentPerception.to_vector()` returns **11 normalized features** in a fixed order: `energy_ratio`, nearest-resource `distance/direction_x/direction_y`, nearest-agent `distance/direction_x/direction_y`, `left/right/top/bottom_boundary_distance`. `[built]`
- **Policy interface.** `AgentPolicy.decide(perception) -> AgentDecision` (replaceable). `[built]` `RuleBasedPolicy` and `NeuralNetworkPolicy`; `[planned]` RL/memory/Transformer policies.
- **Actions.** `ActionExecutor` applies velocity (`movement_speed=50`): `SEEK_RESOURCE / AVOID_AGENT / AVOID_BOUNDARY / IDLE`. `[built]`
- **Artificial life (Phase 5).** `Agent` has `energy/max_energy`, `age`, `max_lifespan`, `survival_time`, `alive`; dies at 0 energy or lifespan expiry; dead agents are archived in `Simulation.dead_agents`; reproduction transfers energy (`threshold=60`, `cost=30`) but **no genetic inheritance**. `[built]`
- **Resources (Phase 3).** Seeded placement/spawning, collection, regeneration, depletion/recovery, resource analytics. `[built]`
- **Simulation core (Phase 1).** `Simulation`, fixed-timestep `SimulationLoop` (`advance`), `SimulationRunner`, `WorldBounds`, Pygame-CE rendering; simulation/visualization separated. `[built]`
- **Analytics (Phase 4).** `PopulationStatistics`, resource analytics snapshots/metrics, generation history. `[built]`
- **Evolution (Phase 6).** Fitness, ranked + tournament selection, reproduction, generation cycles, seeded comparison experiments. `[built]`
- **Neuroevolution (Phase 7).** Genome encode/decode + seeded Gaussian mutation + neural policy for the 11-feature agent observation. `[built]` (evolutionary optimization of policy parameters; not the same as Phase 8A supervised gradient training.)
- **Neural learning (Phase 8A).** NumPy MSE, backpropagation, gradient descent, evaluation, learning curves, multi-seed learning-rate experiments, and an 11–16–4 imitation-learning study comparing class weighting with Xavier initialization. `[built through M83]`

## Two networks, two jobs (important)

ARENA currently has **two different MLP architectures** for **two different purposes**. They share the same feedforward building block (`FeedForwardNetwork`) but are **not interchangeable** and should not be described as the same system.

| Property | Experimental supervised-learning MLP | Agent-policy MLP |
|---|---|---|
| Architecture | **2–16–1** | **11–16–4** |
| Input neurons | 2 | 11 (agent perception vector) |
| Hidden neurons | 16 | 16 |
| Output neurons | 1 | 4 (action scores / one per `DecisionType`) |
| Trainable parameters | **65** | **260** |
| Parameter breakdown | 2×16 + 16 + 16×1 + 1 = 32 + 16 + 16 + 1 | 11×16 + 16 + 4×16 + 4 = 176 + 16 + 64 + 4 |
| Purpose | Controlled supervised-learning experiments (verify/observe learning mechanics) | Agent decision-making inside the simulation |
| Data | Generated numerical dataset (2 inputs → 1 target) | 11-feature agent perception; M82 also collected rule-based teacher demonstrations |
| Learning / optimization | **Backpropagation + gradient descent** (Phase 8A) | **Neuroevolution** (P7) and **supervised imitation learning** (M82 experiment) |
| Used to control live ARENA agents now? | **No** (experimental only) | **Yes, as the neural policy architecture** |
| Trained by Phase 8A supervised experiments? | **Yes** | **Yes** — an offline teacher-imitation checkpoint was trained in M82 and evaluated in simulation in M83; see the results below. |

**Clarity rule:** the 2–16–1 network is an **experimental instrument** for validating the NumPy training stack. The 11–16–4 network is the **agent-policy network**. M82 trained the latter offline to imitate `RuleBasedPolicy`; M83 evaluated that fixed checkpoint inside the simulation. The learning-curve and learning-rate graphs below still belong to the **2–16–1 experimental network only**.

## Experimental results (Phase 8A) — 2–16–1 supervised-learning network

> These plots are evidence for the **experimental 2–16–1 MLP** (65 params) trained with NumPy backpropagation on a **generated numerical dataset**. They are **not** performance plots for the 11–16–4 ARENA agent-policy network and **not** live simulation-agent training.

### Supervised learning curves (M79)

![Supervised learning curves for the experimental 2-16-1 NumPy MLP](results/supervised_learning_curves.png)

**EXPERIMENTAL RESULT — Supervised Learning Curves**
*Experimental NumPy MLP: **2–16–1** (2 inputs, 16 hidden, 1 output; **65 trainable parameters**). Generated numerical dataset (2 input features → 1 target via the experiment’s deterministic `tanh` target function). Not the ARENA agent-policy network.*

- **What the curves mean:** training loss and evaluation loss (MSE) across epochs; epoch 0 represents the initial losses before training updates.
- **Source (traced):** `arena.experiments.supervised_experiment.run_supervised_experiment()` + `arena.visualization.learning_curves.plot_learning_curves()`.
- **Default configuration in code:** 100 training examples, 25 evaluation examples, 100 epochs, learning rate 0.1, seed 42 (reproducible). The plotted image file is the M79 artifact (`results/supervised_learning_curves.png`).

### Learning-rate comparison (M80)

![Learning-rate comparison for the experimental 2-16-1 NumPy MLP](results/learning_rate_comparison.png)

**EXPERIMENTAL RESULT — Learning-Rate Comparison**
*Experimental NumPy MLP: **2–16–1** (**65 trainable parameters**). Four learning rates compared under identical seeded initial conditions. Training and evaluation MSE are shown across epochs.*

- **Configuration (from script/report):** 2–16–1 network, 100 training examples, 25 evaluation examples, 100 epochs, seed 42, learning rates `0.01, 0.05, 0.1, 0.2`. Same dataset sizes/seed/architecture/epoch count across runs.
- **Source (traced):** `scripts/run_learning_rate_comparison.py` → `arena.experiments.learning_rate_comparison.compare_learning_rates()` → `arena.visualization.learning_rate_comparison.plot_learning_rate_comparison()`.
- **Full report:** [`results/learning_rate_comparison.md`](results/learning_rate_comparison.md)

**M80 recorded results (from the committed report):**

| Learning rate | Initial training loss | Final training loss | Initial evaluation loss | Final evaluation loss |
|---:|---:|---:|---:|---:|
| 0.01 | 0.534271 | 0.000040 | 0.632184 | 0.000080 |
| 0.05 | 0.534271 | 0.000026 | 0.632184 | 0.000036 |
| 0.1  | 0.534271 | 0.000031 | 0.632184 | 0.000037 |
| 0.2  | 0.534271 | 0.000234 | 0.632184 | 0.000291 |

**Observations (careful):** all runs started from identical initial losses (same seed/setup). In this run, **0.05** produced the lowest final evaluation loss (0.000036), while **0.2** ended with higher final losses than the other tested rates. This is **one controlled seeded configuration** — it shows learning-rate sensitivity, **not** a universally optimal learning rate. Learning rate matters because it sets the step size of gradient-descent updates (too small = slow; too large = unstable/coarser convergence).

### 3) Multi-seed learning-rate robustness (M81)

![Multi-seed learning-rate robustness for the experimental 2-16-1 NumPy MLP](results/learning_rate_robustness.png)

**EXPERIMENTAL RESULT — Multi-Seed Learning-Rate Robustness**
*Experimental NumPy MLP: **2–16–1** (**65 trainable parameters**). Same supervised setup compared across **5 random seeds** (42, 123, 7, 99, 2026) for 4 learning rates. Solid line = mean MSE; shaded area = ±1 sample standard deviation (`ddof=1`). Early-training view shown; full runs were 100 epochs.*

- **Configuration:** 2–16–1, 100 train / 25 eval, 100 epochs, seeds `42,123,7,99,2026`, learning rates `0.01,0.05,0.1,0.2` (20 total runs).
- **Source (traced):** `scripts/run_learning_rate_robustness.py` → `arena.experiments.learning_rate_robustness.run_learning_rate_robustness()` → `arena.visualization.learning_rate_robustness.plot_learning_rate_robustness()`.
- **Full report:** [`results/learning_rate_robustness.md`](results/learning_rate_robustness.md)

| Learning rate | Mean train loss | Train SD | Mean eval loss | Eval SD |
|---:|---:|---:|---:|---:|
| 0.01 | 0.000224 | 0.000227 | 0.000223 | 0.000228 |
| 0.05 | 0.000064 | 0.000055 | 0.000090 | 0.000085 |
| 0.1  | 0.000049 | 0.000036 | 0.000079 | 0.000071 |
| 0.2  | 0.000110 | 0.000110 | 0.000128 | 0.000122 |

**Observations (careful):** in this 5-seed run, **0.1** had the lowest mean evaluation loss (0.000079); variation across seeds is visible in the SD/shaded bands. Small robustness check only — not a universal ranking.


### Agent-policy imitation learning & Xavier initialization (M82)

M82 moved Phase 8A from a small mathematical learning task to an ARENA decision-making task. We collected demonstrations from the existing `RuleBasedPolicy` teacher and trained the **11–16–4 agent-policy MLP** to imitate its decisions.

This is a separate experiment from the 2–16–1 network and plots above.

**Research question:** *Can the network learn less-represented agent behaviours without losing its ability to learn common behaviours — and how much does weight initialization affect that outcome?*

#### Experimental setup

- **Network:** 11 inputs → 16 hidden neurons → 4 action outputs (**260 trainable parameters**).
- **Inputs:** the 11 normalized perception features already used by ARENA agents.
- **Actions:** `SEEK_RESOURCE`, `AVOID_AGENT`, `AVOID_BOUNDARY`, and `IDLE`.
- **Teacher:** `RuleBasedPolicy`; its selected action is the target label for each recorded observation.
- **Dataset:** **50,400 training examples** and **25,200 evaluation examples**, collected from seeded simulation scenarios.
- **Controlled training settings:** dataset seed 42, network seed 123, shuffle seed 456, learning rate 0.05, and 10 epochs. The baseline and Xavier runs used the same data, architecture, and training settings; initialization was the experimental variable.

#### The problem we observed

The action distribution was uneven: `SEEK_RESOURCE` made up 54.13% of training examples, while `AVOID_BOUNDARY` made up only 5.02%. The baseline learned the common resource-seeking action well but struggled with avoidance actions and did not correctly predict `IDLE` in the raw evaluation predictions.

Inverse-frequency class weighting improved the two avoidance recalls, but reduced `SEEK_RESOURCE` recall and still produced **0% raw `IDLE` recall**. Multiplying the `IDLE` class weight by another factor of three did not solve that failure either. This showed that changing class importance alone was not enough.

A further diagnostic pointed to the network's starting weights. With the original standard-normal initialization, many `tanh` outputs were already close to -1 or +1. Near those extremes, the `tanh` derivative (`1 - output²`) becomes very small, so backpropagation receives a weaker signal for correcting the weights. This is consistent with a **vanishing-gradient / activation-saturation** problem. It was evidence of a contributing factor, not proof that initialization was the only cause.

#### Xavier initialization: a better starting scale

We replaced the standard-normal weight draws with **Xavier uniform initialization**, calculating a separate range for each layer:

```python
limit = np.sqrt(6.0 / (fan_in + fan_out))
weights = rng.uniform(-limit, limit, size=(fan_out, fan_in))
```

Here, `fan_in` is the number of inputs to a layer and `fan_out` is the number of neurons it feeds into. For the 11–16–4 network, the resulting ranges were approximately:

- Input → hidden: **−0.471 to +0.471**
- Hidden → output: **−0.548 to +0.548**

The biases remained zero. Xavier does not remove randomness or guarantee a solution; it gives each layer a more controlled starting scale intended to reduce excessive activation saturation.

#### Raw evaluation results

The table below reports **raw network predictions before action masking**. This matters because ARENA's policy can mask an unavailable action after the network produces its scores; a masked decision is not, by itself, evidence that the network learned that action.

| Training approach | Raw accuracy | SEEK_RESOURCE recall | AVOID_AGENT recall | AVOID_BOUNDARY recall | IDLE recall |
|---|---:|---:|---:|---:|---:|
| Baseline · standard-normal weights | 56.37% | 92.38% | 31.23% | 9.82% | 0% |
| Inverse-frequency class weights | 54.20% | 73.84% | 60.04% | 48.46% | 0% |
| Extra 3× IDLE class weight | 52.68% | 66.35% | 77.66% | 30.50% | 0% |
| **Xavier uniform initialization** | **78.31%** | **91.92%** | **33.29%** | **23.31%** | **100%** |

With Xavier initialization, raw evaluation MSE fell from **0.5813** (baseline) to **0.3020**. The network correctly predicted `IDLE` on all **5,304 of 5,304** IDLE evaluation examples — before action masking. `SEEK_RESOURCE` recall remained close to the baseline, and both avoidance recalls improved over the baseline.

**Research observation:** in this controlled run, improving the initial weight scale was much more effective for the IDLE failure than increasing the IDLE class weight. Xavier also improved overall raw accuracy and evaluation MSE, although the avoidance actions still leave room for improvement.

**Limits of this result:** this is one seeded experiment on a held-out split drawn from the same scenario families, not proof of generalization to entirely new environments or seeds. M83 subsequently evaluated the fixed checkpoint in short, matched simulation episodes; those results are documented below, but they still do not establish generalization to unseen scenario families or long-term survival.

### In-simulation imitation-policy evaluation (M83)

M83 tested whether the fixed **11–16–4 Xavier checkpoint from M82** performs usefully when controlling agents in ARENA. No retraining was performed during this evaluation.

**Research question:** *When placed in the same seeded simulation conditions, does the neural imitation policy perform differently from its rule-based teacher?*

#### Evaluation setup

- **Policies:** the existing RuleBasedPolicy teacher and the fixed M82 Xavier imitation checkpoint (`checkpoints/imitation_policy_xavier_seed_42.npz`).
- **Matched conditions:** both policies were evaluated against copies of the same seeded episode scenarios.
- **Seeds:** `42, 123, 7, 99, 2026`.
- **Per seed:** 10 episodes; each episode began with 5 agents and 3 resources.
- **Episode duration:** 10 seconds at a fixed timestep of `1/60`.
- **Total:** 50 episodes per policy (100 policy-episode runs across both groups).

#### Results

Values are the mean and **sample standard deviation across the five seed-level means** (not 50 independent random seeds).

| Metric | Rule-based teacher | Xavier imitation policy |
|---|---:|---:|
| Resources collected per agent | 21.65 ± 2.24 | **27.76 ± 3.70** |
| Average fitness | 31.65 ± 2.24 | **37.76 ± 3.70** |
| Survival rate | 100% | 100% |
| Average survival time | 10.0 s | 10.0 s |

The neural policy collected **28.23% more resources per agent on average** and collected more resources in **all 5 of the tested seeds**. Both groups survived all of these short episodes.

ARENA's current fitness formula is `resources_collected + survival_time`. Since average survival time was the same for both groups (10 seconds), the observed fitness difference in this experiment came from the resource-collection difference.

#### Interpretation and limits

In these matched, short-horizon experiments, the M82 imitation policy did more than reproduce teacher decisions on a held-out dataset: it achieved higher average resource collection while controlling agents in the simulation. This is useful initial evidence that the learned policy can function in the environment.

The neural policy's across-seed standard deviation for resources per agent (**3.70**) was higher than the rule-based policy's (**2.24**), so the size of its advantage varied more across the five seeds. Five seeds are a small robustness sample, and the standard deviations describe variation among the five seed-level means.

**This does not establish** that the neural policy is generally better, survives longer, or generalizes to unseen environments. Episodes lasted only 10 seconds, all agents survived in both groups, and the scenarios came from the same scenario-generation family with different seeds. Longer episodes, broader scenario variation, and further seeds would be needed to investigate those questions.

**Reproducibility:** `scripts/run_imitation_policy_evaluation.py` runs the comparison using the fixed checkpoint; `scripts/analyze_imitation_policy_evaluation.py` summarizes the saved multi-seed results and generates the Markdown analysis and comparison charts. The evaluation implementation and its tests are in `src/arena/experiments/imitation_policy_evaluation.py` and `tests/test_imitation_policy_evaluation.py`; analysis tests are in `tests/test_imitation_policy_analysis.py`.


## Phase 6 — Evolutionary Foundations `[COMPLETE · M51–M57]`

| Milestone | Implementation (verified) |
|---|---|
| M51 | Generation fitness evaluation (`PopulationStatistics`, living-only + full-population fitness) |
| M52 | Tournament selection (`TournamentSelectionManager`, seeded, unique winners) |
| M53 | Selection + reproduction integration (`select_reproduction_candidates`, `reproduce_selected_candidates`) |
| M54 | Generation-cycle orchestration (`run_generation_cycle` → stats + reproduce + advance) |
| M55 | Simulation-level random seed (`Simulation(seed=...)`, reproducible spawning seed) |
| M56 | Ranked vs tournament comparison across generations (`compare_selection_strategies`) |
| M57 | Selection comparison through real simulation episodes (`SimulationLoop.advance`, autonomous episodes) |

## Phase 7 — Neuroevolution `[COMPLETE · M58–M67]`

Phase 7 connected evolution to neural-network parameters: `NeuralNetworkGenome` (encode/decode weights+biases), `GenomeMutator` (seeded Gaussian mutation), and `NeuralNetworkPolicy` (11-input perception → 4 action scores, masked to available actions). This enables evolving neural agent policies; results should be interpreted experimentally (fitness ≠ general intelligence).

## Phase 8 — Neural Networks and Learning Systems `[CURRENT]`

### Phase 8A — Neural Networks from Scratch `[IN PROGRESS · M68–M83]`

The goal of 8A is to understand and implement the learning loop end-to-end in NumPy before relying on framework abstractions.

| Milestone | Implementation (verified) |
|---|---|
| M68 | Mean Squared Error loss (`mean_squared_error`) |
| M69 | MSE gradient w.r.t. predictions (`mean_squared_error_gradient`) |
| M70 | Output-layer backpropagation + cached forward pass (`forward_with_cache`, output-layer gradients) |
| M71 | Hidden-layer backpropagation (chain rule through `tanh`) |
| M72 | Gradient descent parameter updates (`GradientDescent.step`) |
| M73 | Complete supervised training step (`train_step`) |
| M74 | Epoch-based supervised training loop (`train`, loss history) |
| M75 | Neural-network evaluation without parameter updates (`evaluate`) |
| M76 | Reproducible supervised dataset generation (`SupervisedDataset`, `generate_supervised_dataset`) |
| M77 | Controlled supervised-learning experiment (`run_supervised_experiment`) |
| M78 | Training + evaluation loss tracking across epochs (`evaluation_loss_history`) |
| M79 | Supervised learning-curve visualization (`plot_learning_curves`) |
| M80 | Controlled learning-rate comparison + visualization/report (`compare_learning_rates`, plot, script, saved report) |
| M81 | Multi-seed learning-rate robustness comparison + visualization/report (same 2–16–1 setup across 5 seeds, mean ±1 sample std, plot, script, saved report) |
| M82 | Agent-policy imitation-learning investigation: simulation demonstrations, baseline vs class-weighted training, raw/masked prediction analysis, and Xavier initialization experiment on the 11–16–4 network |
| M83 | Multi-seed in-simulation evaluation of the fixed Xavier imitation checkpoint against the rule-based teacher; per-seed summaries, aggregate analysis, and comparison charts |

**What 8A is right now:** a tested NumPy supervised-learning stack, controlled mathematical experiments on the 2–16–1 network, offline teacher imitation on the 11–16–4 agent-policy network, and an initial multi-seed in-simulation evaluation of that policy.
**What 8A has not established yet:** generalization to entirely new scenario families, long-term survival advantages, mini-batch training, Adam, or PyTorch parity. M83 is a short-horizon evaluation, not a claim of broad or long-term superiority.

**Planned next tracks (not implemented):** 8B Reinforcement Learning / DQN · 8C RNN/LSTM/GRU · 8D Attention/Transformers · 8E World Models. PyTorch remains a **planned comparison** baseline, not the implementation used for the current NumPy training system.

## What’s built so far (phase-wise, short)

| Phase | Built (verified) |
|---|---|
| **1. Simulation Engine** | 2D world (`Vector2D`, `WorldBounds`), fixed-timestep loop, Pygame-CE app/render loop, `python -m arena`. |
| **2. Agents & Decisions** | `Agent` state, 11 normalized perception features, `AgentPolicy` interface, rule-based decisions/actions. |
| **3. Resources** | Resource nodes, seeded spawn/placement, collection, regeneration, depletion/recovery. |
| **4. Analytics** | Population/resource analytics, snapshots, generation/resource metrics. |
| **5. Artificial-Life Lifecycle** | Energy, age, lifespan, death, dead-agent archival, reproduction (energy transfer), lifecycle edge cases. |
| **6. Evolutionary Foundations** | Fitness, ranked/tournament selection, reproduction + generation cycles, seeded strategy comparisons. |
| **7. Neuroevolution** | Genome encode/decode, seeded Gaussian mutation, `NeuralNetworkPolicy` (11→16→4) for evolved agent behavior. |
| **8A. Neural Nets from Scratch (current)** | NumPy MLP, MSE/loss gradients, backprop, gradient descent, train/eval loops, supervised dataset/experiments, learning curves, LR comparison + multi-seed robustness. |

## Full roadmap (1–12; no renaming/reordering)

| Phase | Focus | Status |
|---|---|---|
| 1 | Simulation Engine | ✅ Complete |
| 2 | Agents & Decision-Making | ✅ Complete |
| 3 | Resource Systems | ✅ Complete |
| 4 | Analytics Foundation | ✅ Complete (M43) |
| 5 | Artificial-Life Lifecycle | ✅ Complete (M50) |
| 6 | Evolutionary Foundations | ✅ Complete (M57) |
| 7 | Neuroevolution | ✅ Complete (M67) |
| **8** | **Neural Networks & Learning Systems** (8A NumPy MLP/backprop/SGD + imitation learning; 8B RL/DQN; 8C RNN/LSTM/GRU; 8D Attention/Transformer; 8E World Models) | **Current — 8A in progress (M82)** |
| 9 | Multi-Agent Intelligence | Planned |
| 10 | Swarm Intelligence | Planned |
| 11 | Advanced Artificial-Life Environments | Planned |
| 12 | Research & Experimentation Platform | Planned |

**Latest completed milestone:** **M83 — Evaluate Imitation Policy in Simulation**.
**Current phase:** **Phase 8 — Neural Networks and Learning Systems (8A: Neural Networks from Scratch, in progress).**
**Next milestone:** To be defined after reviewing the M83 findings and selecting the next research question.

## Research domains

Artificial Life · Adaptive Intelligence · Evolutionary Computation · Neuroevolution · Neural Networks (from scratch) · Supervised Learning · *(planned)* Reinforcement Learning · Multi-Agent Systems · Swarm Intelligence · Algorithm Comparison.

## Tech stack

**Core:** Python 3.12.10 (`>=3.12,<3.13`) · NumPy · Pygame-CE
**ML:** PyTorch *(planned comparison only; not used for current NumPy training implementation)*
**Analysis:** Matplotlib *(optional, `analysis` extra; used for learning-curve plots)* · Pandas *(planned)*
**Testing/QA:** Pytest · Ruff
**Dev:** Git · GitHub · VS Code / PowerShell / `.venv`

`pyproject.toml`: `arena-ai-laboratory` v0.1.0; deps `numpy`, `pygame-ce`; optional `dev` (`pytest`, `ruff`), `analysis` (`matplotlib`); Ruff `E,F,I,UP`, line-length 88, py312; pytest `src` + `tests`, `-ra`.

---

## Quick start (PowerShell + VS Code)

```powershell
git clone https://github.com/adoraeden/ARENA.git
cd ARENA
python -m venv .venv                 # or reuse the existing .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"              # core + tests/lint
pip install -e ".[dev,analysis]"     # add Matplotlib for experiment plots
```

```powershell
python -m arena                      # run simulation (Pygame-CE)
pytest                               # run test suite (597 passed locally; re-verify)
ruff check .                         # lint
git status ; git branch --show-current ; git log -5 --oneline
```

**Reproduce the M80 learning-rate comparison (saves graph + report to `results/`):**
```powershell
pip install -e ".[analysis]"
python scripts/run_learning_rate_comparison.py
python scripts/run_learning_rate_robustness.py   # regenerate M81 graph/report
```

**Library sanity check (verified):**
```python
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop

sim = Simulation(seed=42)
loop = SimulationLoop(simulation=sim, fixed_delta_time=1/60, autonomous=True)
loop.advance(0.5)
print(sim.surviving_agent_count, len(sim.dead_agents), sim.total_resource_count)
```

## Project structure (verified)

```text
src/arena/
├── core/           # Vector2D
├── simulation/     # Simulation · SimulationLoop · SimulationRunner · WorldBounds · application · __main__
├── agents/         # Agent (energy/age/lifespan/death) · Perception (11) · AgentPolicy · RuleBasedPolicy · ActionExecutor
├── resources/      # Resource · placement/spawner · regeneration/depletion
├── intelligence/   # FeedForwardNetwork · NeuralNetworkPolicy · NeuralNetworkGenome · GenomeMutator
│                   # loss (MSE + gradient) · backpropagation · optimizer (GradientDescent) · training (train_step/train/evaluate)
├── evolution/      # FitnessEvaluator · SelectionManager · TournamentSelectionManager · ReproductionManager · GenerationManager
├── analytics/      # PopulationStatistics · resource analytics
├── experiments/    # selection_comparison (P6) · policy_comparison (P7)
│                   # supervised_dataset · supervised_experiment · learning_rate_comparison · learning_rate_robustness (P8A)
└── visualization/  # Pygame-CE renderer/window · learning_curves · learning_rate_comparison · learning_rate_robustness

scripts/
├── run_learning_rate_comparison.py
└── run_learning_rate_robustness.py

results/
├── learning_rate_comparison.md       # tracked
├── learning_rate_comparison.png      # tracked
├── learning_rate_robustness.md       # M81 report
├── learning_rate_robustness.png      # M81 graph
└── supervised_learning_curves.png    # M79 graph

tests/              # pytest suite (see tests/test_*.py; 597 passing at M80)
docs/               # architecture / decisions / research-notes (project docs)
checkpoints/  configs/  results/  (generated/working dirs)
```

---

## How every milestone works

**Understand → plan → small tested change → observe → record → meaningful commit.** Explain why; explain code; no large unexplained dumps; no rewrites; preserve architecture; inspect & extend (don't recreate); no renumbering; no unverified "tests passed." Test + diff review → milestone commit `Phase N - Milestone NN: [verified title]` → push. No "lesson"; no contribution farming.

**Vision:** a continuously evolving artificial world where different forms of intelligence can be built, tested, and studied. **License:** MIT.
**Build. Experiment. Observe. Evolve.**
