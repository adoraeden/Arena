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

`Python 3.12.10` · `NumPy` · `Pygame-CE` · `Pytest` · `Ruff` · `Git`
**Phases 1–7 complete** · **Phase 4 = M43** · **Phase 5 = M50** · **Phase 6 = M57** · **Phase 7 = M67** · **Phase 8A = in progress through M74** · **Test suite passing** · **Ruff clean**
`adoraeden/ARENA` (private) · CPU-first · no paid APIs

> Build artificial worlds. Introduce intelligent agents. Give them problems to solve. Then observe what happens.
> **Where artificial intelligence meets artificial life. Build. Experiment. Observe. Evolve.**

ARENA is a **research environment**, not just a simulation. Agents live in simulated worlds and **survive, adapt, learn, evolve, compete, cooperate, and decide**; we study *what* emerges, *how* it emerges, and *why* one approach beats another. Visualization only lets us **observe** — **simulation + intelligence + analytics + experiments** are what make it research. **Neural networks from scratch:** we implement the core learning machinery ourselves using NumPy — loss calculation, gradients, backpropagation, gradient descent, complete training steps, and an epoch-based training loop — to understand the mathematics and computation normally abstracted by high-level ML frameworks.

---

## Architecture

```mermaid
flowchart LR
  E[Simulated Environment<br/>world · resources · obstacles · conditions] --> P[Agent Perception<br/>11 normalized obs · energy · nearby agents · resources]
  P --> I[Intelligence<br/>rule-based → neural → RL → memory + prediction → evolutionary + multi-agent]
  I --> A[Actions + Simulation<br/>move · collect · interact · survive · reproduce]
  A --> E
  A --> AN[Analytics + Experiments<br/>fitness · performance · diversity · learning curves · comparisons]
  AN --> I
```

**Evolutionary foundations `[Phase 6 complete]` → neuroevolution `[Phase 7 complete]` → neural-network learning `[Phase 8 current]`**

```mermaid
flowchart TD
  G[Initial population<br/>policy / genome] --> R[Run simulation episode]
  R --> F[Compute fitness<br/>resources + survival]
  F --> S{Selection<br/>Ranked OR Tournament}
  S --> C[Reproduce selected<br/>+ inherited network parameters + seeded mutation]
  C --> N[Next generation + diversity]
  N --> R
  N --> CP[Generation statistics + checkpoint<br/><i>stats built; checkpoints planned</i>]
```

## Under the hood *(verified)*

- **Perception.** `AgentPerception.to_vector()` → **11 normalized:** `energy_ratio`; nearest-resource `distance + (x,y)`; nearest-agent `distance + (x,y)`; `left/right/top/bottom_boundary`. `AgentPolicy.decide(perception) -> AgentDecision` — **interchangeable**. `[built]` `RuleBasedPolicy`, `NeuralNetworkPolicy`; `[planned]` RL / memory / Transformer.
- **Action.** `ActionExecutor` → velocity (`movement_speed=50`); `SEEK_RESOURCE / AVOID_AGENT / AVOID_BOUNDARY / IDLE`.
- **Artificial life `[Phase 5]`.** `Agent`: `energy/max_energy`, `age`, `max_lifespan`, `survival_time`, `alive`; `die()`; energy in/out w/ lifecycle; **die at 0 energy or lifespan expiry**; **archived `Simulation.dead_agents`**; active + archived population stats; **reproduction transfers energy**; neural-network parameter encoding and mutation are implemented in Phase 7.
- **Resources `[Phase 3]`.** `Resource`; seeded `ResourcePlacer` / `ResourceSpawner`; collection; **regeneration + dynamic spawning + depletion/recovery**; lifecycle. `Simulation` resource metrics.
- **Simulation `[Phase 1]`.** `Simulation`, `SimulationLoop` (**fixed timestep + accumulator**; `autonomous`; `advance(elapsed)`), `SimulationRunner`, `WorldBounds`, Pygame-CE render; `python -m arena`. `Simulation.seed`; `fixed_delta_time`. **Separate sim/visualization.**
- **Analytics `[Phase 4]`.** `PopulationStatistics`, population + **resource analytics**, `ResourceAnalyticsSnapshot`, `ResourceAnalytics`, aggregated + environmental resource analytics.
- **Neural intelligence `[Phases 7–8A]`.** `FeedForwardNetwork`, `NeuralNetworkPolicy`, `NeuralNetworkGenome`, `GenomeMutator`; NumPy implementations for MSE, gradients, backpropagation, gradient descent, training steps, and epoch-based training.

## Phase 6 — Evolutionary Foundations `[COMPLETE · M51–M57]`

What shipped:

| Milestone | What was implemented |
|---|---|
| **M51** | **Generation fitness evaluation** — `PopulationStatistics` adds `generation_average_fitness`, `generation_best_fitness`, `generation_number`, `total_agents`, `living_agents`, `dead_agents`, `average_fitness`, `best_fitness`; living-only vs **full-population (living + archived/dead)** fitness; `FitnessEvaluator`. |
| **M52** | **Tournament selection** — `TournamentSelectionManager`: `selection_ratio` (0 < r ≤ 1), `tournament_size ≥ 1`, seeded `rng`, repeated `sample`, `max`, **unique winners**; output count `ceil(n × ratio)`; empty → `[]`; validation. |
| **M53** | **Selection + reproduction integration** — `Simulation.select_reproduction_candidates()`, `reproduce_selected_candidates()`, `reproduction_manager`, `reproduce_agent()`. |
| **M54** | **Generation-cycle orchestration** — `Simulation.run_generation_cycle()` → `record_generation_statistics()` + `reproduce_selected_candidates()` + `advance_generation()`; returns `(PopulationStatistics, offspring)`. `GenerationManager`. |
| **M55** | **Simulation-level random seed** — `Simulation(seed=…)`; reproducible `ResourceSpawner` seed (`42` if `None`); *note:* `TournamentSelectionManager.rng` must be constructed with `random.Random(seed)` to be seeded (Simulation doesn't auto-inject it); `compare_selection_strategies` does. |
| **M56** | **Compare selection strategies across generations** — `experiments.compare_selection_strategies(...)`; `SelectionComparisonResult`; `_copy_population`; **Ranked (`SelectionManager`) vs Tournament**; identical seeded starts; `generations`. |
| **M57** | **Evaluate selection strategies through simulation episodes** — run `SimulationLoop(..., autonomous=True)`, `advance(episode_duration)`, then `run_generation_cycle()`; `episode_duration`, `fixed_delta_time`; per-generation history. |

**Core evolutionary components `[built]`.**
```text
FitnessEvaluator      resources_collected × resource_weight  +  survival_time × survival_weight
SelectionManager      ranked top-k                          selection_ratio = 0.5
TournamentSelection   repeated k-way fitness tournaments   tournament_size = 3
ReproductionManager   energy transfer; threshold = 60; cost = 30
GenerationManager     history + advance + per-generation stats
Simulation.run_generation_cycle()
experiments.compare_selection_strategies(  ← run the P6 comparison
    initial_agents, generations, selection_ratio=0.5, tournament_size=3,
    seed=42, episode_duration=10.0, fixed_delta_time=1/60)
```

**Research question (P6):** *How do fitness function + selection strategy influence population performance?* **Compare ranked vs tournament selection on identical seeded starts; measure per-generation `average/best` + `generation_average/generation_best`, survival, resources, living/dead, total; run repeated seeds; ask why one wins; document limitations** *(Phase 6 used the existing policy substrate; neural-network policies and parameter evolution were developed in Phase 7. Results aren't guaranteed; fitness ≠ intelligence.)*

## Phase 7 — Neuroevolution `[COMPLETE · M58–M67]`

Goal: let evolution optimize **neural-network parameters.** Phase 6 established which agents reproduce; Phase 7 connected evolutionary processes to neural-network policies and their parameters.

- **Genome representation:** `NeuralNetworkGenome` encodes a network's weights and biases into a flat array and decodes them back into a network.
- **Seeded mutation:** `GenomeMutator` applies configurable Gaussian mutations to selected parameters.
- **Neural policy:** `NeuralNetworkPolicy` consumes the 11-feature perception vector and uses four output scores to select an available action.
- **Evaluation:** compare rule-based, random, and evolved neural agents.

**Research question:** *Can evolutionary search improve a neural agent's policy, and how do evolved agents compare with rule-based and random baselines?* Results are evaluated experimentally, not assumed.
## Phase 8 — Neural Networks and Learning Systems `[CURRENT]`

**Phase 8A — Neural Networks from Scratch `[IN PROGRESS · M68–M74]`**

We are building a trainable NumPy MLP and implementing the learning machinery ourselves rather than delegating the underlying calculations to PyTorch.

| Milestone | What was implemented |
|---|---|
| **M68** | Mean Squared Error (MSE) loss. |
| **M69** | MSE gradients with respect to predictions. |
| **M70** | Output-layer backpropagation and cached forward-pass activations. |
| **M71** | Hidden-layer backpropagation. |
| **M72** | Gradient descent and parameter updates. |
| **M73** | Complete supervised training step. |
| **M74** | Dataset-based training loop with epochs and loss history. |

The current training examples are manually created numerical data for controlled supervised-learning experiments, not observations or target labels collected from ARENA agents. The training loop processes one example at a time; evaluation on unseen data, mini-batches, Adam, and the PyTorch comparison remain future work.

**Next direction:** evaluate generalization on unseen examples, then continue training experiments and connect the MLP to actual ARENA agent decisions through a properly designed learning setup.

**Remaining Phase 8 tracks:** 8B Reinforcement Learning and DQN · 8C RNN/LSTM/GRU · 8D Attention and Transformers · 8E World Models.

## Full roadmap *(1–12; Phases 1–7 complete; see authoritative `ROADMAP.md`)*

| Phase | Focus | Status |
|---|---|---|
| 1 | Simulation Engine | ✅ |
| 2 | Agents & Decision-Making | ✅ |
| 3 | Resource Systems | ✅ |
| 4 | Analytics Foundation | ✅ (M43) |
| 5 | Artificial-Life Lifecycle (M44–M50) | ✅ (M50) |
| **6** | **Evolutionary Foundations (M51–M57)** | **✅ (M57)** |
| **7** | **Neuroevolution (M58–M67)** | **✅ Complete** |
| **8** | **Neural Networks & Learning** *(8A NumPy→PyTorch MLP/backprop/SGD/Adam · 8B RL/DQN · 8C RNN/LSTM/GRU · 8D Attention/Transformer · 8E World Models)* | **Current — 8A in progress (M68–M74)** |
| 9 | Multi-Agent Intelligence | Planned |
| 10 | Swarm Intelligence | Planned |
| 11 | Advanced Artificial-Life Environments | Planned |
| 12 | Research & Experimentation Platform *(Phase-6 comparison = seed)* | Planned |

**Latest completed milestone:** **M74 — Implement Complete Training Loop**. **Current phase:** **Phase 8A — Neural Networks from Scratch**. **Next direction:** evaluate the trained network on unseen data; confirm the next milestone scope after inspecting the current code and tests.

## Research domains

Artificial Life · Adaptive Intelligence · Evolutionary Computation · Neural Intelligence · Supervised Learning · Reinforcement Learning · Multi-Agent · Swarm Intelligence · Algorithm Comparison.

## Tech stack

**Core:** Python 3.12.10 · NumPy · Pygame-CE · **ML:** PyTorch *(planned)* · **Analysis:** Pandas · Matplotlib *(planned; P6 results are returned data, no dashboard yet)* · **Testing/QA:** Pytest · Ruff · **Dev:** Git · GitHub. `pyproject.toml` (`arena-ai-laboratory`, `>=3.12,<3.13`, Ruff E/F/I/UP 88; pytest `pythonpath=src`,`testpaths=tests`,`-ra`).

---

## Quick start *(PowerShell + VS Code)*

```powershell
git clone https://github.com/adoraeden/ARENA.git
cd ARENA
python -m venv .venv                 # repo ships .venv; reuse it
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"              # or: pip install -r requirements.txt
```

```powershell
python -m arena                      # run simulation
pytest                               # run the test suite
ruff check .                         # lint
git status ; git branch --show-current ; git log -5 --oneline
```

**Phase-6 experiment**
```python
from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.experiments.selection_comparison import compare_selection_strategies

agents = [
    Agent(position=Vector2D(100 + 20 * i, 300), velocity=Vector2D(10, 0))
    for i in range(30)
]

result = compare_selection_strategies(
    initial_agents=agents,
    generations=10,
    selection_ratio=0.5,
    tournament_size=3,
    seed=42,
    episode_duration=10.0,
)

for ranked, tournament in zip(result.ranked_history, result.tournament_history):
    print(ranked.generation_number,
          ranked.average_fitness, tournament.average_fitness,
          ranked.generation_best_fitness, tournament.generation_best_fitness)
```

**Basic library use** *(verified)*
```python
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
sim = Simulation(seed=42)
loop = SimulationLoop(simulation=sim, fixed_delta_time=1/60, autonomous=True)
loop.advance(0.5)
print(sim.surviving_agent_count, len(sim.dead_agents), sim.total_resource_count)
snap, offspring = sim.run_generation_cycle()
```

## Project structure *(verified; planned items are marked)*

```
src/arena/
├── core/          # Vector2D
├── simulation/    # Simulation · SimulationLoop · SimulationRunner · WorldBounds · __main__ · application
├── agents/        # Agent(energy,age,lifespan,death) · Perception(11) · AgentPolicy · RuleBasedPolicy · ActionExecutor
├── resources/     # nodes · seeded spawn · collection · regeneration · depletion
├── intelligence/  # FeedForwardNetwork · NeuralNetworkPolicy · NeuralNetworkGenome · GenomeMutator
│                  # loss · backpropagation · optimizer · NumPy training step + epoch loop
├── evolution/     # Fitness · SelectionManager + TournamentSelectionManager · Reproduction · Generation   [ +mutation +crossover +inheritance ]
├── analytics/     # PopulationStatistics · resource analytics
├── experiments/   # selection_comparison (P6)   [ → E1–E6, reproducible reports, dashboard ]
└── visualization/ # Pygame-CE
tests/  docs/(architecture,decisions,research-notes)  checkpoints/  results/  configs/  scripts/
```

---

## How every milestone works

**Understand → plan → small tested change → observe → record → meaningful commit.** Explain why; explain code; no large unexplained dumps; no rewrites; preserve architecture; inspect & extend (**don't recreate**); no renumbering; no unverified "tests passed." Test + diff review → **milestone commit `Phase N - Milestone NN: [verified title]`** → **push.** No "lesson"; no contribution farming. Full process + honesty rules: `PROJECT_STATUS.md`; long-term plan: **`ROADMAP.md`.** 

**Vision:** a continuously evolving artificial world where different forms of intelligence can be built, tested, and studied. **License:** MIT. **Build. Experiment. Observe. Evolve.**
