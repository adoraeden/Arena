# ARENA — Vision and Project Scope

## Identity
**ARENA (Adaptive Intelligence Research Laboratory)** is a reproducible simulation and experimentation platform for developing, studying, and comparing autonomous agents in dynamic artificial-life environments.

ARENA is both an engineering project and an empirical research programme. It supports implementation of intelligent agents and controlled investigation of their behaviour.

## Purpose
The platform provides an abstract environment in which autonomous agents can perceive a changing environment; make decisions using different policy and learning mechanisms; interact with resources and other agents; experience energy, survival, and lifecycle constraints; learn from data or interaction; be selected and evolved; and be evaluated under repeatable conditions.

The central interest is how different approaches behave, learn, adapt, and perform under controlled conditions, and how outcomes change when the environment or constraints change.

## Working research direction
**Adaptive decision-making under changing environmental conditions.**

This is intentionally broad and provisional. It gives existing work a coherent direction without prematurely committing ARENA to a specific application domain or claiming novelty. The initial setting remains the abstract resource-foraging world.

## Two complementary contributions
1. **Reproducible experimental platform:** maintain a reliable environment and engineering foundation that allows agent approaches to be implemented, run, inspected, and compared under documented conditions.
2. **Comparative empirical investigation:** conduct controlled comparisons and produce evidence about strengths, weaknesses, and limits of different approaches.

These are complementary. The platform enables experiments; experiments reveal what the platform needs next.

## Scope
Current focus:
- artificial-life and resource-foraging simulation;
- autonomous agent perception and decision-making;
- rule-based and learned policies;
- supervised learning and imitation learning;
- tabular reinforcement learning;
- evolutionary computation and neuroevolution;
- reproducible, multi-seed experimental comparisons;
- future multi-agent and collective behaviour investigations when supported by the roadmap.

The project is not currently committed to a particular real-world application or physical deployment domain.

## What ARENA is not
- Not primarily a 2D game; visualisation supports observation.
- Not a collection of unrelated AI demonstrations.
- Not a claim that every implemented algorithm is novel.
- Not a claim that reward or fitness automatically measures intelligence.
- Not committed to adopting every modern model architecture.
- Not required to prove that neural, evolutionary, or RL approaches always outperform simpler policies.

## Evidence and claims
Distinguish:
- **Implemented:** present in code.
- **Tested:** covered by tests or verified execution.
- **Experimentally evaluated:** assessed under a described design.
- **Observed:** directly visible in measured results.
- **Hypothesised:** a proposed explanation not yet established.
- **Planned:** possible future work, not an existing capability.

A result must include enough context to understand what was measured: seeds, episodes, conditions, metrics, and limitations. Avoid generalising beyond tested conditions.

## How the project evolves
ARENA maintains two connected forms of progress:
1. Engineering progress through the existing P1–P12 roadmap and milestone history.
2. Research progress through questions, hypotheses, experimental designs, results, and follow-up investigations.

The phase roadmap is preserved. Workstreams operate across it rather than replacing it. New engineering milestones should be justified by a learning objective, research requirement, or concrete quality improvement.
