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

`Python 3.12` · `NumPy` · `Pygame-CE` · `Pytest` · `Ruff` · `Git`
**336 tests passing** · **Phase 4 complete (M43)** · **Next: M44** · **CPU-only** · **no paid APIs**

> Build artificial worlds. Introduce intelligent agents. Give them problems to solve. Then observe what happens.
> **Where artificial intelligence meets artificial life. Build. Experiment. Observe. Evolve.**

ARENA is a **research platform, not just a simulation.** Build a 2D world, drop in autonomous agents, give them energy/resources/obstacles, and study how they **survive, adapt, learn, evolve, compete, cooperate, and decide** — **measure it, don't just watch it.** Building **two things at once:** a modular AI research platform, and real understanding of programming, math, algorithms, and ML.

---

## Architecture

```mermaid
flowchart LR
  W[Simulated Environment<br/>world · resources · obstacles · conditions] --> P[Agent Perception<br/>11 normalized obs]
  P --> I[Intelligence<br/>rule-based → neural → RL → memory → evolutionary + multi-agent]
  I --> A[Actions + Simulation<br/>move · collect · interact · survive]
  A --> W
  A --> AN[Analytics + Experiments<br/>fitness · performance · diversity · curves · comparisons]
  AN --> I
```

**Evolution loop** *(selection/crossover/mutation/checkpoints = Phase 7, planned; base scaffolding `[built]`)*

```mermaid
flowchart TD
  G[Initial population<br/>random policy / genome] --> R[Run episode]
  R --> F[Compute fitness]
  F --> S[Selection]
  S --> C[Crossover + seeded mutation]
  C --> N[Next generation + diversity]
  N --> R
  N --> CP[Checkpoint + per-generation metrics]
```

## Under the hood

- **Perception.** Every agent sees exactly **11 normalized features** — own `energy_ratio`, nearest-resource distance + (x,y), nearest-agent distance + (x,y), four boundary distances — in a fixed order via `AgentPerception.to_vector()`.
- **Brain.** `AgentPolicy.decide(perception) -> AgentDecision`, interchangeable. Today `RuleBasedPolicy`; next a **pure-NumPy MLP** (11→32→16→action) built from scratch; weights + biases form a **genome**. *(planned)*
- **Action.** `ActionExecutor` → velocity; discrete `SEEK_RESOURCE / AVOID_AGENT / AVOID_BOUNDARY / IDLE`.
- **Survival.** Energy burns over time; collecting restores it; death at 0.
- **Evolution.** Fitness → selection → reproduction → **crossover + seeded mutation** → next generation; **population diversity**; **checkpoints**. *(scaffolding `[built]`; mutation/inheritance planned)*
- **Reproducibility.** Seeded RNG, **fixed timestep** (`fixed_delta_time` + accumulator), modular `Simulation` / `SimulationLoop`, no globals, 336 tests, Ruff.

```python
sim.execute_agent_action(agent)   # observe -> policy.decide -> apply action
```

## Research domains

Artificial Life · Adaptive Intelligence · Evolutionary Computation · Neural Intelligence · Reinforcement Learning · Multi-Agent Systems · Swarm Intelligence · Algorithm Comparison. **[base + scaffolding built; NN/RL/swarm/combined-EVOLVE planned]**

## Tech stack

**Core:** Python · NumPy · Pygame-CE · **ML:** PyTorch *(planned)* · **Analysis:** Pandas · Matplotlib *(planned)* · **Testing/QA:** Pytest · Ruff · **Dev:** Git · GitHub. CPU-only; no paid APIs.

---

## Quick start

```bash
git clone https://github.com/<you>/ARENA.git && cd ARENA
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # or: pip install -r requirements.txt
```

```bash
python -m arena                    # launch the simulation
pytest                             # full suite (336 passing)
ruff check .                       # lint
```

**Use it as a library**
```python
from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
from arena.simulation.world import WorldBounds

sim = Simulation(world=WorldBounds(width=800, height=600))
sim.add_agent(Agent(position=Vector2D(400, 300), velocity=Vector2D(10, 5)))

loop = SimulationLoop(simulation=sim, fixed_delta_time=1/60, autonomous=True)
loop.advance(elapsed_time=0.5)                 # ~30 fixed timesteps

print("alive:", sim.surviving_agent_count, "resources:", sim.total_resource_count)
```

## Project structure

```
src/arena/
├── core/          # Vector2D + shared primitives
├── simulation/    # Simulation · SimulationLoop · SimulationRunner · WorldBounds
├── agents/        # Agent · Perception(11→vector) · AgentPolicy · RuleBasedPolicy · ActionExecutor
├── resources/     # nodes · spawning · collection · regeneration · depletion
├── intelligence/  # [empty → NumPy MLP + MLPPolicy + genome]  ← tech core
├── evolution/     # Fitness · Selection · Reproduction · Generation   [+ mutation/crossover planned]
├── analytics/     # population + resource stats
├── experiments/   # [empty → E1–E6 + algorithm benchmarking planned]
└── visualization/ # Pygame-CE window + renderer
tests/  docs/  configs/  checkpoints/  results/  scripts/
```

---

## Current status

- **Phase 4 complete** (M43 — environmental resource analytics); baseline preserved.
- **Next: Phase 5 — Artificial-Life Lifecycle, milestone M44.**
- 336 tests · Ruff clean · reproducible seeds · milestone-based commits.

## Roadmap (condensed; per updated roadmap)

| Phase | Focus | Status |
|---|---|---|
| 1 | Simulation Engine | ✅ |
| 2 | Agents & Decision-Making | ✅ |
| 3 | Resource Systems | ✅ |
| 4 | Analytics Foundation | ✅ (M43) |
| **5** | **Artificial-Life Lifecycle (M44–M50)** | **Next** |
| 6 | Evolutionary Foundations | Planned |
| 7 | **Neuroevolution** | Planned |
| **8** | **Neural Networks & Learning — 8A NumPy→PyTorch · 8B RL/DQN · 8C RNN/LSTM/GRU · 8D Attention/Transformer · 8E World Models** | **Major technical core · Planned** |
| 9 | Multi-Agent Intelligence | Planned |
| 10 | Swarm Intelligence | Planned |
| 11 | Advanced Artificial-Life Environments | Planned |
| 12 | Research & Experimentation Platform | Planned |

**Phase 5 (M44–M50):** M44 energy-limited survival → M45 energy accounting → M46 aging/lifespan → M47 death → M48 population updates → M49 basic reproduction → M50 integration + edge-case tests.

**The roadmap is what ARENA can become, not a checklist to rush.** Honest status: **NN / RL / neuroevolution / swarm / combined artificial-life are planned, not yet built** — `intelligence/` + `experiments/` are empty; current policy is rule-based. Phase 8 (proper backprop + RL + RNN + Transformer + world models) gets real time. *Planning baseline, not deadlines.*

## How each milestone works

Understand → plan → small tested change → observe → record → **meaningful commit.** Done = works + tests pass + you understand it. No artificial contribution farming.

---

**Vision:** a continuously evolving artificial world where different forms of intelligence can be built, tested, and studied. **License:** MIT.
