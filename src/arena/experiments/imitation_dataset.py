
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from arena.agents.agent import Agent
from arena.agents.decision import (
    AgentDecision,
    DecisionType,
    RuleBasedPolicy,
)
from arena.agents.perception import AgentPerception
from arena.agents.policy import AgentPolicy
from arena.core.vector import Vector2D
from arena.resources.placement import ResourcePlacer
from arena.resources.resource import Resource
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
from arena.simulation.world import WorldBounds


@dataclass
class DemonstrationRecorder:
    """Record observations and decisions made by a teacher policy."""

    teacher: AgentPolicy = field(default_factory=RuleBasedPolicy)
    observations: list[tuple[float, ...]] = field(default_factory=list)
    actions: list[DecisionType] = field(default_factory=list)

    def decide(self, perception: AgentPerception) -> AgentDecision:
        """Record an observation and the teacher's resulting decision."""
        decision = self.teacher.decide(perception)

        self.observations.append(perception.to_vector())
        self.actions.append(decision.action)

        return decision


def collect_episode_demonstrations(
    agents: list[Agent],
    resources: list[Resource],
    episode_duration: float = 10.0,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int | None = 42,
    enable_resource_spawning: bool = True,
) -> DemonstrationRecorder:
    """Collect teacher demonstrations during one simulation episode."""
    if not agents:
        raise ValueError("At least one agent is required.")

    if any(not agent.alive for agent in agents):
        raise ValueError("All agents must be alive at the start of an episode.")

    if any(agent.genome is not None for agent in agents):
        raise ValueError(
            "Demonstration agents must not have neural genomes."
        )

    if episode_duration <= 0:
        raise ValueError("Episode duration must be greater than zero.")

    if fixed_delta_time <= 0:
        raise ValueError("Fixed delta time must be greater than zero.")

    if not isinstance(enable_resource_spawning, bool):
        raise ValueError("Resource spawning setting must be a boolean.")

    world = WorldBounds()
    resource_spawner = None

    if not enable_resource_spawning:
        resource_spawner = ResourceSpawner(
            world=world,
            max_active_resources=0,
            seed=42 if seed is None else seed,
        )

    recorder = DemonstrationRecorder()

    simulation = Simulation(
        agents=agents,
        resources=resources,
        seed=seed,
        world=world,
        resource_spawner=resource_spawner,
        decision_system=recorder,
    )

    loop = SimulationLoop(
        simulation=simulation,
        fixed_delta_time=fixed_delta_time,
        autonomous=True,
    )

    loop.advance(episode_duration)

    return recorder


def collect_multiple_episode_demonstrations(
    episodes: Sequence[tuple[list[Agent], list[Resource]]],
    episode_duration: float = 10.0,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int | None = 42,
    enable_resource_spawning: bool = True,
) -> list[DemonstrationRecorder]:
    """Collect demonstrations from multiple independent episodes."""
    if not episodes:
        raise ValueError("At least one episode is required.")

    recorders = []
    used_agent_ids: set[int] = set()
    used_resource_ids: set[int] = set()

    for episode_index, (agents, resources) in enumerate(episodes):
        for agent in agents:
            if id(agent) in used_agent_ids:
                raise ValueError(
                    "Each episode must use fresh agent instances."
                )
            used_agent_ids.add(id(agent))

        for resource in resources:
            if id(resource) in used_resource_ids:
                raise ValueError(
                    "Each episode must use fresh resource instances."
                )
            used_resource_ids.add(id(resource))

        episode_seed = (
            None if seed is None else seed + episode_index
        )

        recorder = collect_episode_demonstrations(
            agents=agents,
            resources=resources,
            episode_duration=episode_duration,
            fixed_delta_time=fixed_delta_time,
            seed=episode_seed,
            enable_resource_spawning=enable_resource_spawning,
        )

        recorders.append(recorder)

    return recorders


ACTION_ORDER = (
    DecisionType.SEEK_RESOURCE,
    DecisionType.AVOID_AGENT,
    DecisionType.AVOID_BOUNDARY,
    DecisionType.IDLE,
)


def encode_action(action: DecisionType) -> np.ndarray:
    """Convert one action into a four-value bipolar target."""
    if not isinstance(action, DecisionType):
        raise ValueError("Action must be a DecisionType.")

    return np.array(
        [
            1.0 if candidate == action else -1.0
            for candidate in ACTION_ORDER
        ],
        dtype=float,
    )


def count_action_examples(
    targets: np.ndarray,
) -> dict[DecisionType, int]:
    """Count how many examples represent each possible action."""
    targets = np.asarray(targets, dtype=float)

    if targets.ndim != 2 or targets.shape[1] != len(ACTION_ORDER):
        raise ValueError("Targets must have four columns.")

    if not np.all(np.isfinite(targets)):
        raise ValueError("Targets must contain finite values.")

    if not np.all(np.isin(targets, (-1.0, 1.0))):
        raise ValueError("Targets must contain only -1 and +1.")

    selected_counts = np.count_nonzero(targets == 1.0, axis=1)

    if np.any(selected_counts != 1):
        raise ValueError("Each target must select exactly one action.")

    return {
        action: int(np.count_nonzero(targets[:, index] == 1.0))
        for index, action in enumerate(ACTION_ORDER)
    }


def encode_actions(actions: Sequence[DecisionType]) -> np.ndarray:
    """Convert multiple actions into a two-dimensional target array."""
    encoded = [encode_action(action) for action in actions]

    return np.asarray(encoded, dtype=float).reshape(-1, len(ACTION_ORDER))


@dataclass(frozen=True)
class ImitationDataset:
    """Store training and evaluation demonstrations."""

    training_inputs: np.ndarray
    training_targets: np.ndarray
    evaluation_inputs: np.ndarray
    evaluation_targets: np.ndarray


def _prepare_demonstration_split(
    recorders: Sequence[DemonstrationRecorder],
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert recorded episodes into neural-network input and target arrays."""
    if not recorders:
        raise ValueError(f"{split_name} episodes cannot be empty.")

    observations = []
    actions = []

    for recorder in recorders:
        if len(recorder.observations) != len(recorder.actions):
            raise ValueError(
                "Each observation must have a corresponding action."
            )

        observations.extend(recorder.observations)
        actions.extend(recorder.actions)

    if not observations:
        raise ValueError(f"{split_name} episodes contain no demonstrations.")

    inputs = np.asarray(observations, dtype=float)

    if inputs.ndim != 2 or inputs.shape[1] != 11:
        raise ValueError("Each observation must contain 11 features.")

    if not np.all(np.isfinite(inputs)):
        raise ValueError("Observations must contain finite values.")

    targets = encode_actions(actions)

    return inputs, targets


def build_imitation_dataset(
    training_recorders: Sequence[DemonstrationRecorder],
    evaluation_recorders: Sequence[DemonstrationRecorder],
) -> ImitationDataset:
    """Build separate training and evaluation arrays from recorded episodes."""
    all_recorders = [*training_recorders, *evaluation_recorders]

    if len({id(recorder) for recorder in all_recorders}) != len(all_recorders):
        raise ValueError("Each episode recorder must be unique.")

    training_inputs, training_targets = _prepare_demonstration_split(
        training_recorders,
        "Training",
    )

    evaluation_inputs, evaluation_targets = _prepare_demonstration_split(
        evaluation_recorders,
        "Evaluation",
    )

    return ImitationDataset(
        training_inputs=training_inputs,
        training_targets=training_targets,
        evaluation_inputs=evaluation_inputs,
        evaluation_targets=evaluation_targets,
    )


def create_imitation_episode_scenarios(
    episode_count: int = 10,
    agents_per_episode: int = 5,
    resources_per_episode: int = 3,
    seed: int | None = 42,
) -> list[tuple[list[Agent], list[Resource]]]:
    """Create independent, reproducible random simulation scenarios."""
    if (
        isinstance(episode_count, bool)
        or not isinstance(episode_count, int)
        or episode_count <= 0
    ):
        raise ValueError("Episode count must be a positive integer.")

    if (
        isinstance(agents_per_episode, bool)
        or not isinstance(agents_per_episode, int)
        or agents_per_episode <= 0
    ):
        raise ValueError("Agents per episode must be a positive integer.")

    if (
        isinstance(resources_per_episode, bool)
        or not isinstance(resources_per_episode, int)
        or resources_per_episode < 0
    ):
        raise ValueError("Resources per episode cannot be negative.")

    world = WorldBounds()
    rng = random.Random(seed)
    episodes = []

    for _ in range(episode_count):
        agent_seed = rng.randrange(0, 2**32)
        resource_seed = rng.randrange(0, 2**32)

        agent_rng = random.Random(agent_seed)
        agents = []

        for _ in range(agents_per_episode):
            radius = 8

            for _ in range(1000):
                position = Vector2D(
                    x=agent_rng.uniform(
                        radius,
                        world.width - radius,
                    ),
                    y=agent_rng.uniform(
                        radius,
                        world.height - radius,
                    ),
                )

                if all(
                    position.distance_to(existing.position)
                    >= radius + existing.radius
                    for existing in agents
                ):
                    agents.append(
                        Agent(
                            position=position,
                            velocity=Vector2D(0.0, 0.0),
                            radius=radius,
                        )
                    )
                    break
            else:
                raise ValueError(
                    "Could not place all agents without overlapping."
                )

        resource_placer = ResourcePlacer(
            world=world,
            seed=resource_seed,
        )

        resources = resource_placer.create_resources(
            count=resources_per_episode,
            occupied_positions=[
                (agent.position, agent.radius)
                for agent in agents
            ],
        )

        episodes.append((agents, resources))

    return episodes


def create_idle_imitation_episode_scenarios(
    episode_count: int = 3,
    seed: int | None = 42,
) -> list[tuple[list[Agent], list[Resource]]]:
    """Create episodes where the teacher has no reason to move."""
    if (
        isinstance(episode_count, bool)
        or not isinstance(episode_count, int)
        or episode_count <= 0
    ):
        raise ValueError("Episode count must be a positive integer.")

    world = WorldBounds()
    rng = random.Random(seed)
    episodes = []

    for _ in range(episode_count):
        position = Vector2D(
            x=rng.uniform(world.width * 0.25, world.width * 0.75),
            y=rng.uniform(world.height * 0.25, world.height * 0.75),
        )

        agent = Agent(
            position=position,
            velocity=Vector2D(0.0, 0.0),
            radius=8,
        )

        episodes.append(([agent], []))

    return episodes


def create_controlled_imitation_episode_scenarios(
    variations_per_scenario: int = 2,
    seed: int | None = 42,
) -> list[tuple[list[Agent], list[Resource]]]:
    """Create scenarios covering individual and combined teacher conditions."""
    if (
        isinstance(variations_per_scenario, bool)
        or not isinstance(variations_per_scenario, int)
        or variations_per_scenario <= 0
    ):
        raise ValueError("Variations per scenario must be a positive integer.")

    rng = random.Random(seed)

    scenario_templates = (
        # One agent, one available resource.
        (((500, 350),), ((700, 350),)),

        # One agent, no resources or other agents.
        (((500, 350),), ()),

        # Two nearby agents, with a resource available.
        (((450, 350), (530, 350)), ((700, 500),)),

        # Two nearby agents, without resources.
        (((450, 350), (530, 350)), ()),

        # One agent near the left boundary, with a resource.
        (((50, 350),), ((250, 350),)),

        # One agent near a boundary and another nearby agent.
        (((50, 350), (125, 350)), ((300, 500),)),

        # Two agents just outside the agent-avoidance threshold.
        (((400, 350), (550, 350)), ((700, 500),)),

        # One agent just outside the left-boundary threshold.
        (((130, 350),), ((300, 350),)),
    )

    episodes = []

    for _ in range(variations_per_scenario):
        for agent_positions, resource_positions in scenario_templates:
            agents = []

            for x, y in agent_positions:
                position = Vector2D(
                    x + rng.uniform(-5.0, 5.0),
                    y + rng.uniform(-5.0, 5.0),
                )

                agents.append(
                    Agent(
                        position=position,
                        velocity=Vector2D(0.0, 0.0),
                        radius=8,
                        energy=rng.choice((25.0, 50.0, 75.0, 100.0)),
                    )
                )

            resources = [
                Resource(
                    position=Vector2D(
                        x + rng.uniform(-5.0, 5.0),
                        y + rng.uniform(-5.0, 5.0),
                    )
                )
                for x, y in resource_positions
            ]

            episodes.append((agents, resources))

    return episodes


def generate_imitation_dataset(
    training_episode_count: int = 10,
    evaluation_episode_count: int = 3,
    agents_per_episode: int = 5,
    resources_per_episode: int = 3,
    episode_duration: float = 10.0,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int | None = 42,
    idle_training_episode_count: int = 10,
    idle_evaluation_episode_count: int = 3,
    controlled_training_variations: int = 2,
    controlled_evaluation_variations: int = 2,
) -> ImitationDataset:
    """Generate demonstrations from random, IDLE and controlled scenarios."""

    for name, count in (
        ("Idle training episode count", idle_training_episode_count),
        ("Idle evaluation episode count", idle_evaluation_episode_count),
        ("Controlled training variations", controlled_training_variations),
        ("Controlled evaluation variations", controlled_evaluation_variations),
    ):
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise ValueError(f"{name} must be a non-negative integer.")

    # Generate normal random training and evaluation scenarios.
    training_episodes = create_imitation_episode_scenarios(
        episode_count=training_episode_count,
        agents_per_episode=agents_per_episode,
        resources_per_episode=resources_per_episode,
        seed=seed,
    )

    evaluation_seed = None if seed is None else seed + 1

    evaluation_episodes = create_imitation_episode_scenarios(
        episode_count=evaluation_episode_count,
        agents_per_episode=agents_per_episode,
        resources_per_episode=resources_per_episode,
        seed=evaluation_seed,
    )

    # Collect demonstrations from normal episodes.
    training_collection_seed = None if seed is None else seed + 10_000
    evaluation_collection_seed = None if seed is None else seed + 20_000

    training_recorders = collect_multiple_episode_demonstrations(
        episodes=training_episodes,
        episode_duration=episode_duration,
        fixed_delta_time=fixed_delta_time,
        seed=training_collection_seed,
    )

    evaluation_recorders = collect_multiple_episode_demonstrations(
        episodes=evaluation_episodes,
        episode_duration=episode_duration,
        fixed_delta_time=fixed_delta_time,
        seed=evaluation_collection_seed,
    )

    # Generate separate resource-free IDLE scenarios.
    idle_training_episodes = (
        create_idle_imitation_episode_scenarios(
            episode_count=idle_training_episode_count,
            seed=None if seed is None else seed + 30_000,
        )
        if idle_training_episode_count
        else []
    )

    idle_evaluation_episodes = (
        create_idle_imitation_episode_scenarios(
            episode_count=idle_evaluation_episode_count,
            seed=None if seed is None else seed + 40_000,
        )
        if idle_evaluation_episode_count
        else []
    )

    # Collect IDLE demonstrations with resource spawning disabled.
    if idle_training_episodes:
        idle_training_recorders = collect_multiple_episode_demonstrations(
            episodes=idle_training_episodes,
            episode_duration=episode_duration,
            fixed_delta_time=fixed_delta_time,
            seed=None if seed is None else seed + 50_000,
            enable_resource_spawning=False,
        )
        training_recorders.extend(idle_training_recorders)

    if idle_evaluation_episodes:
        idle_evaluation_recorders = collect_multiple_episode_demonstrations(
            episodes=idle_evaluation_episodes,
            episode_duration=episode_duration,
            fixed_delta_time=fixed_delta_time,
            seed=None if seed is None else seed + 60_000,
            enable_resource_spawning=False,
        )
        evaluation_recorders.extend(idle_evaluation_recorders)

    # Generate controlled training and evaluation scenarios independently.
    controlled_training_episodes = (
        create_controlled_imitation_episode_scenarios(
            variations_per_scenario=controlled_training_variations,
            seed=None if seed is None else seed + 70_000,
        )
        if controlled_training_variations
        else []
    )

    controlled_evaluation_episodes = (
        create_controlled_imitation_episode_scenarios(
            variations_per_scenario=controlled_evaluation_variations,
            seed=None if seed is None else seed + 80_000,
        )
        if controlled_evaluation_variations
        else []
    )

    # Collect controlled demonstrations without automatic resource spawning.
    if controlled_training_episodes:
        controlled_training_recorders = collect_multiple_episode_demonstrations(
            episodes=controlled_training_episodes,
            episode_duration=episode_duration,
            fixed_delta_time=fixed_delta_time,
            seed=None if seed is None else seed + 90_000,
            enable_resource_spawning=False,
        )
        training_recorders.extend(controlled_training_recorders)

    if controlled_evaluation_episodes:
        controlled_evaluation_recorders = collect_multiple_episode_demonstrations(
            episodes=controlled_evaluation_episodes,
            episode_duration=episode_duration,
            fixed_delta_time=fixed_delta_time,
            seed=None if seed is None else seed + 100_000,
            enable_resource_spawning=False,
        )
        evaluation_recorders.extend(controlled_evaluation_recorders)

    return build_imitation_dataset(
        training_recorders=training_recorders,
        evaluation_recorders=evaluation_recorders,
    )
