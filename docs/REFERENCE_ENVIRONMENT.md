# ARENA Reference Environment and Evaluation Protocol

**Status:** R1 working reference contract  
**Scope:** The current abstract resource-foraging simulation and the single-agent tabular Q-learning baseline used in M86–M87.  
**Source basis:** The implementation and relevant tests currently in `src/arena/` and `tests/`. This document describes implemented behaviour; it does not prescribe future environment changes.

## 1. Purpose and scope

This document records the environment configuration and evaluation mechanics that experiments must identify when they use ARENA's current resource-foraging world.

The values below describe the current Q-learning reference setup where an experiment-specific override is noted. They are not claims that every ARENA simulation uses identical settings.

The environment is a two-dimensional rectangular world in which agents move, observe nearby resources and boundaries, collect resources by contact, consume energy over time, and may die through energy depletion or lifespan expiry.

## 2. World

| Property | Current value / behaviour |
|---|---|
| Width | 1,000 world units |
| Height | 700 world units |
| Geometry | Rectangular world bounds |
| Boundary handling | An agent crossing a boundary is placed back at the valid edge; an outward velocity component is reversed |
| Fixed simulation step in M86–M87 | 1/60 second |

The world dimensions come from `WorldBounds`. Boundary distances in observations are measured from the agent's edge (position adjusted by its radius), then normalized by the corresponding world dimension.

## 3. Agents

The scenario generator used by the Q-learning experiment creates agents with:

| Property | Value |
|---|---:|
| Radius | 8 world units |
| Initial velocity | (0, 0) |
| Initial energy | 100 |
| Maximum energy | 100 |
| Initial collected resources | 0 |
| Default maximum lifespan | 1,000 simulated seconds |

Agent positions are generated within the world bounds. The scenario generator checks that starting agents do not overlap one another. The Q-learning configuration uses one agent per episode.

The action executor has a default movement speed of 50 world units per simulated second. A non-idle action sets velocity in the selected direction at that speed. IDLE sets velocity to zero.

## 4. Resources

The scenario generator creates three resources per Q-learning episode. Each resource uses the current `Resource` defaults unless explicitly overridden:

| Property | Value |
|---|---:|
| Initial quantity | 100 resource units |
| Radius | 10 world units |
| Regeneration rate | 2 resource units per second |
| Collection rate | 10 resource units per second while in contact |

Resource placement avoids overlap with the starting agents and other resources. The simulation collects a resource when the distance between agent and resource centres is no greater than the sum of their radii.

The simulation regenerates existing resources before processing agent movement and collection in each update. Collection is therefore affected by resource depletion and ongoing regeneration.

### Dynamic spawning

The general `ResourceSpawner` can create additional resources on a timer. Its default configuration uses a 5-second spawn interval, two resources per spawn, and a maximum of ten active resources.

The M83 imitation-policy evaluator does not pass an explicit `ResourceSpawner` to `Simulation`, so it uses this default spawning behaviour. Its three generated resources are initial resources, not a fixed total resource count; both compared policies receive matched initial scenarios and the same episode seed for the spawner.

The M86 and M87 Q-learning training/evaluation setup explicitly sets `max_active_resources=0`, so no additional resources are spawned during those episodes. The three initially generated resources remain the scenario's resource population; their quantities can still regenerate.

## 5. Agent observations

`PerceptionSystem` produces an 11-value numerical observation:

1. Agent energy ratio.
2. Normalized distance to the nearest available resource.
3. Resource direction X.
4. Resource direction Y.
5. Normalized distance to the nearest other living agent.
6. Agent direction X.
7. Agent direction Y.
8. Distance to the left boundary.
9. Distance to the right boundary.
10. Distance to the top boundary.
11. Distance to the bottom boundary.

Resource and other-agent distances are normalized by the world diagonal. Direction values are normalized direction vectors. When no available resource or other living agent exists, its distance is represented as 1.0 and its direction as (0, 0). Boundary distances are normalized by world width or height.

Energy ratio is clamped to the interval [0, 1].

## 6. Actions and execution

The action vocabulary is:

| Action | Effect |
|---|---|
| `SEEK_RESOURCE` | Move toward the nearest available resource |
| `AVOID_AGENT` | Move in the opposite direction from a nearby living agent |
| `AVOID_BOUNDARY` | Move inward, away from a nearby world boundary |
| `IDLE` | Stop moving |

The Q-learning action mask is state-dependent:
- IDLE is always available.
- SEEK_RESOURCE is available when the encoded resource state is not ABSENT.
- AVOID_AGENT is available when the encoded state indicates a nearby agent.
- AVOID_BOUNDARY is available when the encoded state indicates boundary danger.

Only available actions are considered when selecting an action or calculating the maximum next-state Q-value. In the single-agent M86–M87 configuration, AVOID_AGENT is not available because there is no other learning-environment agent nearby.

The Q-learning action adapter converts each selected action into an `AgentDecision`. The `ActionExecutor` applies the resulting direction as velocity.

## 7. Tabular Q-learning state representation

The `StateEncoder` converts continuous observations into four discrete components:

| Component | Values | Default classification |
|---|---|---|
| Energy | LOW, MEDIUM, HIGH | LOW at or below 1/3; MEDIUM above 1/3 through 2/3; HIGH above 2/3 |
| Resource proximity | ABSENT, NEARBY, FAR | ABSENT when no resource direction exists and distance is 1; NEARBY at normalized distance ≤ 0.25; otherwise FAR |
| Nearby agent | Boolean | True when normalized distance ≤ 0.1 and a non-zero direction exists |
| Boundary danger | Boolean | True when the closest normalized boundary distance is ≤ 0.1 |

The theoretical Cartesian state space contains up to 3 × 3 × 2 × 2 = **36 combinations**. This is an upper bound on combinations, not a statement that every combination is reachable or has been visited.

An unvisited Q-table state uses the table's initial action values when queried. The frozen evaluator uses a read-only lookup so evaluation of a previously unrecorded state does not add a row to the saved table.

## 8. Time, movement, energy and lifecycle

The Q-learning experiment uses:
- 600 simulation steps per episode;
- fixed delta time of 1/60 second per step;
- 10 simulated seconds per episode.

At each simulation update, the current implementation:
1. Regenerates existing resources.
2. Updates each living agent for its active portion of the time step.
3. Moves the agent and resolves world boundaries.
4. Collects resources that overlap the agent.
5. Consumes energy.
6. Restores energy from harvested resources when the agent remains alive.
7. Archives agents that have died.
8. Advances global simulation time and updates the resource spawner.

Current Q-learning simulation defaults used by M86–M87:

| Setting | Value |
|---|---:|
| Energy consumption | 1 energy unit per second |
| Energy restored per collected resource unit | 2 energy units |
| Maximum energy | 100 |
| Maximum lifespan | 1,000 seconds |
| Episode duration | 10 seconds |

An agent that collects nothing and remains alive for a full ten-second episode consumes 10 energy units, leaving 90. The ten-second experiment is therefore much shorter than the default lifespan and does not create meaningful energy-depletion pressure for an agent starting at full energy. Resource collection can restore energy, subject to the maximum-energy limit.

## 9. Reward definition

The default `RewardCalculator` weights are:
- resource weight: 1.0;
- survival-time weight: 1.0;
- death penalty: 10.0.

For one transition:

`reward = resource_gain + survival_time_gain - death_cost`

The death cost is applied when the agent changes from alive to dead during that transition. Surviving without collecting resources still produces reward through survival-time gain.

With 600 steps of 1/60 second, an agent that survives all ten seconds and collects nothing accumulates 10 reward points. This explains why a zero-resource episode can still have a total reward of 10 under the current reward definition.

## 10. Randomness and reproducibility

The Q-learning experiments use separate seeded sources for different parts of the run:

- The scenario generator uses the supplied scenario seed to derive per-episode agent-placement and resource-placement seeds.
- Agent placement uses its derived random generator.
- Resource placement uses a `ResourcePlacer` random generator initialized with its derived seed.
- The Q-learning learner has its own random generator initialized from the training seed. It is used by epsilon-greedy action selection during training.
- Each episode also receives an episode seed for its simulation/resource-spawner configuration. Dynamic spawning is disabled in the M86–M87 Q-learning setup.

For a reproducible run, record the code revision, scenario seed, learner seed, episode seed construction, environment configuration, training parameters, evaluation parameters and checkpoint identity. Reproduction is scoped to the same implementation and configuration; a seed alone is not a complete experiment specification.

## 11. M86–M87 Q-learning reference protocol

### Training configuration

| Setting | Value |
|---|---|
| Training seeds | 42, 123, 7, 99, 2026 |
| Episodes per seed | 100 |
| Learning agents per episode | 1 |
| Initial resources per episode | 3 |
| Steps per episode | 600 |
| Fixed timestep | 1/60 second |
| Episode duration | 10 seconds |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay rate | 0.99 |
| Learning rate | 0.1 |
| Discount factor | 0.99 |

Each training seed starts a fresh learner and Q-table. The same Q-table is updated throughout that seed's 100 episodes.

### M87 frozen evaluation configuration

| Setting | Value |
|---|---|
| Checkpoints evaluated | Five (one from each training seed) |
| Evaluation episodes per checkpoint | 10 |
| Total evaluation episodes | 50 |
| Evaluation scenario seed | 2027 for every checkpoint |
| Learning agents per episode | 1 |
| Initial resources per episode | 3 |
| Steps per episode | 600 |
| Fixed timestep | 1/60 second |
| Action selection | Greedy, deterministic tie-breaking |
| Q-learning updates | Disabled |
| Exploration | Disabled |

The same scenario seed gives every checkpoint the same generated starting scenarios. Each policy is loaded from its own checkpoint. The evaluator records resources collected, reward, survival time, final energy, action counts and encountered-state coverage. It checks that the Q-table and learner random-number-generator state are unchanged.

### Metrics and units

| Metric | Definition / unit |
|---|---|
| Resources collected | Resource quantity collected by the agent, in resource units per episode |
| Total reward | Sum of transition rewards over an episode, in reward points |
| Survival time | Simulated seconds survived during the episode |
| Final energy | Agent energy units at episode end |
| Survival rate | Fraction of evaluation episodes in which the agent remains alive at episode end |
| Action counts | Number of times each action was selected in the episode |
| State coverage | Number of unique encoded states encountered; known/unseen status is relative to stored training Q-table states |

## 12. Known limitations of this reference setup

- The ten-second horizon begins with full energy and uses energy consumption of 1 unit per second. It does not meaningfully test low-energy decision-making or energy-driven extinction.
- The default lifespan is 1,000 seconds, far longer than the ten-second episode.
- The one-agent configuration cannot evaluate agent avoidance or multi-agent competition.
- The Q-table has a theoretical state space of up to 36 combinations, but M87 checkpoints stored only four states each. M87's evaluation encountered no states outside those stored rows; this does not establish broad state coverage.
- The training and evaluation scenarios use the same scenario-generation function with different seeds. The M87 evaluation uses new random placements, but not entirely unseen scenario families.
- Only five training seeds and ten evaluation episodes per checkpoint were used.
- The current reward assigns positive reward to survival time even without resource collection. Reward alone must not be treated as a measure of resource-acquisition success.
- M87 evaluated Q-learning checkpoints; it did not compare Q-learning directly against the rule-based or imitation policies under a newly controlled common protocol.

These limitations bound the current evidence. They are not, by themselves, proof of a defect in the simulation or of a general limitation of Q-learning.

## 13. Relevant implementation and test locations

Implementation:
- `src/arena/simulation/world.py`
- `src/arena/simulation/engine.py`
- `src/arena/simulation/loop.py`
- `src/arena/agents/agent.py`
- `src/arena/agents/perception.py`
- `src/arena/agents/action.py`
- `src/arena/agents/decision.py`
- `src/arena/resources/resource.py`
- `src/arena/resources/placement.py`
- `src/arena/resources/spawner.py`
- `src/arena/intelligence/reinforcement_learning.py`
- `src/arena/experiments/q_learning_experiment.py`
- `src/arena/experiments/q_learning_policy_evaluation.py`

Relevant tests:
- `tests/test_simulation.py`
- `tests/test_simulation_loop.py`
- `tests/test_agent.py`
- `tests/test_resource.py`
- `tests/test_reinforcement_learning.py`
- `tests/test_q_learning_experiment.py`
- `tests/test_q_learning_policy_evaluation.py`

## 14. R1 exit work still required

The source-backed environment contract is now paired with [BASELINE_EVALUATION_PROTOCOL.md](BASELINE_EVALUATION_PROTOCOL.md), which defines historical baseline reproduction and a proposed matched policy comparison.

Before treating R1 as complete:
1. Verify the required rule-based, imitation, and Q-learning checkpoints are present and record their provenance.
2. Implement a common evaluator that loads the eligible frozen policies and runs the shared 50-scenario bank defined by the protocol.
3. Add tests for identical starting scenarios, independent simulation copies, frozen policy state, and artifact integrity.
4. Verify that raw per-episode records and reproducible aggregate reports are saved with code revision, configuration, scenario IDs, and checkpoint hashes.
5. Review the resulting runner and tests against the reference contract and protocol.

R1 does not require changing the simulation engine unless the common evaluation work exposes a specific, evidence-backed requirement.
