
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
**Phases 1–6 complete** · **Phase 4 = M43** · **Phase 5 = M50** · **Phase 6 = complete through M57** · **Phase 7 = current** · **391 tests passing** · **Ruff clean**
`adoraeden/ARENA` (private) · `main` + `origin/main` synced · HEAD `b9a025c` · CPU-only · no paid APIs

> Build artificial worlds. Introduce intelligent agents. Give them problems to solve. Then observe what happens.
> **Where artificial intelligence meets artificial life. Build. Experiment. Observe. Evolve.**

ARENA is a **research environment**, not just a simulation. Agents live in simulated worlds and **survive, adapt, learn, evolve, compete, cooperate, and decide**; we study *what* emerges, *how* it emerges, and *why* one approach beats another. Visualization only lets us **observe** — **simulation + intelligence + analytics + experiments** are what make it research. **Two things built together:** the platform + real programming / math / algorithms / ML understanding.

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

**Evolutionary foundations `[complete Phase 6]` → neuroevolution `[Phase 7 planned]`**

```mermaid
flowchart TD
  G[Initial population<br/>policy / genome] --> R[Run simulation episode]
  R --> F[Compute fitness<br/>resources + survival]
  F --> S{Selection<br/>Ranked OR Tournament}
  S --> C[Reproduce selected<br/>+ inheritance + seeded mutation<br/><i>Phase 7 planned</i>]
  C --> N[Next generation + diversity<br/><i>partial; diversity planned</i>]
  N --> R
  N --> CP[Generation statistics + checkpoint<br/><i>stats built; checkpoints planned</i>]
```

## Under the hood *(verified)*

- **Perception.** `AgentPerception.to_vector()` → **11 normalized:** `energy_ratio`; nearest-resource `distance + (x,y)`; nearest-agent `distance + (x,y)`; `left/right/top/bottom_boundary`. `AgentPolicy.decide(perception) -> AgentDecision` — **interchangeable**. `[built]` `RuleBasedPolicy`; `[planned]` MLP / RL / memory / Transformer.
- **Action.** `ActionExecutor` → velocity (`movement_speed=50`); `SEEK_RESOURCE / AVOID_AGENT / AVOID_BOUNDARY / IDLE`.
- **Artificial life `[Phase 5]`.** `Agent`: `energy/max_energy`, `age`, `max_lifespan`, `survival_time`, `alive`; `die()`; energy in/out w/ lifecycle; **die at 0 energy or lifespan expiry**; **archived `Simulation.dead_agents`**; active + archived population stats; **reproduction transfers energy**; **no genetic inheritance yet.**
- **Resources `[Phase 3]`.** `Resource`; seeded `ResourcePlacer` / `ResourceSpawner`; collection; **regeneration + dynamic spawning + depletion/recovery**; lifecycle. `Simulation` resource metrics.
- **Simulation `[Phase 1]`.** `Simulation`, `SimulationLoop` (**fixed timestep + accumulator**; `autonomous`; `advance(elapsed)`), `SimulationRunner`, `WorldBounds`, Pygame-CE render; `python -m arena`. `Simulation.seed`; `fixed_delta_time`. **Separate sim/visualization.**
- **Analytics `[Phase 4]`.** `PopulationStatistics`, population + **resource analytics**, `ResourceAnalyticsSnapshot`, `ResourceAnalytics`, aggregated + environmental resource analytics. *(Note: **"population diversity" is planned for Phase 7**, not in P6's metrics.)*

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

**Research question (P6):** *How do fitness function + selection strategy influence population performance?* **Compare ranked vs tournament selection on identical seeded starts; measure per-generation `average/best` + `generation_average/generation_best`, survival, resources, living/dead, total; run repeated seeds; ask why one wins; document limitations** *(fitness currently = resources + survival; no neural policy; no inheritance yet; results aren't guaranteed; fitness ≠ intelligence).*

## Phase 7 — Neuroevolution `[CURRENT · PLANNED]`

Goal: let evolution optimize **neural-network parameters.** Phase 6 = *which agents reproduce*; Phase 7 = *what information is inherited + how it changes.*

1. **Small working NN first** (Phase 8A's NumPy MLP can serve; don't evolve arbitrary arrays; don't pretend they're intelligence).
2. **Genome:** encode/decode **weights + biases.** 3. **Seeded mutation** + mutation strength. 4. **Crossover** where useful. 5. **Inheritance:** parents → offspring; currently `ReproductionManager` copies energy setup only. 6. **Selection + reproduction + generations** wiring. 7. **Fitness + population diversity.** 8. **Checkpoint save/load.** 9. **Benchmarks:** random · rule-based · evolved.
**Research:** can evolutionary search improve policy? mutation strength? diversity preservation? evolved vs rule-based?
**[not built]** `intelligence/` empty; no `mutation.py`/`genome.py`; no checkpointing. **Keep baselines separate.**

## Full roadmap *(1–12; Phases 1–6 complete; see authoritative `ROADMAP.md`)*

| Phase | Focus | Status |
|---|---|---|
| 1 | Simulation Engine | ✅ |
| 2 | Agents & Decision-Making | ✅ |
| 3 | Resource Systems | ✅ |
| 4 | Analytics Foundation | ✅ (M43) |
| 5 | Artificial-Life Lifecycle (M44–M50) | ✅ (M50) |
| **6** | **Evolutionary Foundations (M51–M57)** | **✅ (M57)** |
| **7** | **Neuroevolution** | **Current → Planned** |
| 8 | **Neural Networks & Learning** *(8A NumPy→PyTorch MLP/backprop/SGD/Adam · 8B RL/DQN · 8C RNN/LSTM/GRU · 8D Attention/Transformer · 8E World Models; ~4–7 mo)* | Planned |
| 9 | Multi-Agent Intelligence | Planned |
| 10 | Swarm Intelligence | Planned |
| 11 | Advanced Artificial-Life Environments | Planned |
| 12 | Research & Experimentation Platform *(Phase-6 comparison = seed)* | Planned |

**Latest completed milestone:** **M57**. **Current phase:** **Phase 7**. **Next milestone:** **M58** *(number ok; **title/scope not yet established — inspect repo + Phase-7 scope first; don't renumber; don't move NN-RL/Transformer-style topics incorrectly; build small NN before evolving it**)*. *(Pre-P6 recorded "M51 title/scope TBD"; P6 has since shipped M51–M57.)*

## Research domains

Artificial Life · Adaptive Intelligence · **Evolutionary Computation** *(fitness, selection, tournament, reproduction, generations, reproducibility, **selection-strategy comparison**; mutation/crossover next)* · Neural Intelligence · Reinforcement Learning · Multi-Agent · Swarm · Algorithm Comparison. **[base + P6 built; NN/RL/swarm planned]**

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
pytest                               # 391 passed
ruff check .                         # Ruff clean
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

## Project structure *(verified; items in `[ ]` are planned)*

```
src/arena/
├── core/          # Vector2D
├── simulation/    # Simulation · SimulationLoop · SimulationRunner · WorldBounds · __main__ · application
├── agents/        # Agent(energy,age,lifespan,death) · Perception(11) · AgentPolicy · RuleBasedPolicy · ActionExecutor
├── resources/     # nodes · seeded spawn · collection · regeneration · depletion
├── intelligence/  # [ empty → MLP + MLPPolicy + genome ]        ← Phase 7/8A
├── evolution/     # Fitness · SelectionManager + TournamentSelectionManager · Reproduction · Generation   [ +mutation +crossover +inheritance ]
├── analytics/     # PopulationStatistics · resource analytics
├── experiments/   # selection_comparison (P6)   [ → E1–E6, reproducible reports, dashboard ]
└── visualization/ # Pygame-CE
tests/  docs/(architecture,decisions,research-notes)  checkpoints/  results/  configs/  scripts/
```

---

## How every milestone works

**Understand → plan → small tested change → observe → record → meaningful commit.** Explain why; explain code; no large unexplained dumps; no rewrites; preserve architecture; inspect & extend (**don't recreate**); no renumbering; no unverified "tests passed." Test + diff review → **milestone commit `Phase N - Milestone NN: [verified title]`** → **push.** No "lesson"; no contribution farming. Full process + honesty rules: `PROJECT_STATUS.md`; long-term plan: **`ROADMAP.md`.** *(This artifact = output only; no changes; no push.)*

**Vision:** a continuously evolving artificial world where different forms of intelligence can be built, tested, and studied. **License:** MIT. **Build. Experiment. Observe. Evolve.**

---

**Corrections vs my last version:** P1–6 not just 1–4; P4/5/6 done; P6 = M51–M57 (added + corrected; M49 note preserved); P6 components + real `compare_selection_strategies`; **391** not 336/360; HEAD `b9a025c`; repo `adoraeden/ARENA`; `experiments/` not empty; Phase-7 current; honesty on what P6 does **not** include (no NN in P6, no mutation/inheritance/diversity/checkpoints, no NN-RL/Transformer in P7 confusion, no guaranteed results, seed details); accurate verified usage snippets.
