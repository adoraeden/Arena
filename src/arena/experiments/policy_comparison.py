
from dataclasses import dataclass

from arena.agents.agent import Agent
from arena.agents.decision import RandomPolicy, RuleBasedPolicy
from arena.agents.policy import AgentPolicy
from arena.analytics.population import PopulationStatistics
from arena.evolution.fitness import FitnessEvaluator
from arena.evolution.reproduction import ReproductionManager
from arena.evolution.selection import SelectionManager
from arena.intelligence.genome import NeuralNetworkGenome
from arena.intelligence.mutation import GenomeMutator
from arena.intelligence.network import FeedForwardNetwork
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop


@dataclass(frozen=True)
class PolicyComparisonResult:
    """Store performance histories for three decision-making approaches."""

    rule_based_history: list[PopulationStatistics]
    random_history: list[PopulationStatistics]
    evolved_neural_history: list[PopulationStatistics]


def _copy_population(
    agents: list[Agent],
    initialize_neural_genomes: bool,
    seed: int,
) -> list[Agent]:
    """Create an independent population with optional neural genomes."""
    copied_agents = []

    for index, agent in enumerate(agents):
        genome = None

        if initialize_neural_genomes:
            network = FeedForwardNetwork(
                input_size=11,
                hidden_size=16,
                output_size=4,
                seed=seed + index,
            )
            genome = NeuralNetworkGenome.from_network(network)

        copied_agents.append(
            Agent(
                position=agent.position,
                velocity=agent.velocity,
                radius=agent.radius,
                resources_collected=agent.resources_collected,
                energy=agent.energy,
                max_energy=agent.max_energy,
                alive=agent.alive,
                survival_time=agent.survival_time,
                age=agent.age,
                max_lifespan=agent.max_lifespan,
                genome=genome,
            )
        )

    return copied_agents


def _create_simulation(
    initial_agents: list[Agent],
    policy: AgentPolicy,
    seed: int,
    selection_ratio: float,
    initialize_neural_genomes: bool,
) -> Simulation:
    """Build an independent simulation for one decision-making policy."""
    return Simulation(
        agents=_copy_population(
            agents=initial_agents,
            initialize_neural_genomes=initialize_neural_genomes,
            seed=seed,
        ),
        seed=seed,
        decision_system=policy,
        fitness_evaluator=FitnessEvaluator(),
        selection_manager=SelectionManager(
            selection_ratio=selection_ratio,
        ),
        reproduction_manager=ReproductionManager(
            genome_mutator=GenomeMutator(seed=seed),
        ),
    )


def compare_agent_policies(
    initial_agents: list[Agent],
    generations: int,
    selection_ratio: float = 0.5,
    seed: int = 42,
    episode_duration: float = 10.0,
    fixed_delta_time: float = 1.0 / 60.0,
) -> PolicyComparisonResult:
    """Compare rule-based, random and evolving neural agent populations."""
    if generations < 1:
        raise ValueError("Generations must be at least one.")

    if episode_duration <= 0:
        raise ValueError("Episode duration must be greater than zero.")

    if fixed_delta_time <= 0:
        raise ValueError("Fixed delta time must be greater than zero.")

    simulations = [
        _create_simulation(
            initial_agents,
            RuleBasedPolicy(),
            seed,
            selection_ratio,
            initialize_neural_genomes=False,
        ),
        _create_simulation(
            initial_agents,
            RandomPolicy(seed=seed),
            seed,
            selection_ratio,
            initialize_neural_genomes=False,
        ),
        _create_simulation(
            initial_agents,
            RuleBasedPolicy(),
            seed,
            selection_ratio,
            initialize_neural_genomes=True,
        ),
    ]

    loops = [
        SimulationLoop(
            simulation=simulation,
            fixed_delta_time=fixed_delta_time,
            autonomous=True,
        )
        for simulation in simulations
    ]

    histories: list[list[PopulationStatistics]] = [
        [],
        [],
        [],
    ]

    for _ in range(generations):
        for loop in loops:
            loop.advance(episode_duration)

        for simulation, history in zip(simulations, histories):
            snapshot, _ = simulation.run_generation_cycle()
            history.append(snapshot)

    return PolicyComparisonResult(
        rule_based_history=histories[0],
        random_history=histories[1],
        evolved_neural_history=histories[2],
    )
