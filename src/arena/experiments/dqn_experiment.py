
from dataclasses import dataclass
from math import isfinite

from arena.agents.agent import Agent
from arena.experiments.imitation_dataset import (
    create_imitation_episode_scenarios,
)
from arena.experiments.q_learning_experiment import (
    create_q_learning_decision,
)
from arena.intelligence.dqn import (
    DQNQNetwork,
    DQNStateEncoder,
    DQNTrainer,
    ReplayBuffer,
)
from arena.intelligence.reinforcement_learning import (
    EpsilonScheduler,
    Experience,
    QLearning,
    RewardCalculator,
    RLState,
    StateEncoder,
)
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
from arena.simulation.world import WorldBounds


@dataclass
class DQNAgent:
    """Select actions using a trained or training DQN network."""

    network: DQNQNetwork
    seed: int | None = None

    def __post_init__(self) -> None:
        import random

        if not isinstance(self.network, DQNQNetwork):
            raise ValueError("network must be a DQNQNetwork")

        self.rng = random.Random(self.seed)
        self.state_encoder = DQNStateEncoder()

    def select_action(
        self,
        state: RLState,
        epsilon: float = 0.1,
    ):
        """Select an available action using epsilon-greedy exploration."""
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not isfinite(epsilon)
            or not 0 <= epsilon <= 1
        ):
            raise ValueError("epsilon must be between 0 and 1")

        available_actions = QLearning.available_actions(state)

        if self.rng.random() < epsilon:
            return self.rng.choice(available_actions)

        inputs = self.state_encoder.encode(state)
        q_values = self.network.forward(inputs)

        available_indices = [
            self.network.ACTION_ORDER.index(action)
            for action in available_actions
        ]

        highest_value = max(
            q_values[index] for index in available_indices
        )

        best_actions = [
            self.network.ACTION_ORDER[index]
            for index in available_indices
            if q_values[index] == highest_value
        ]

        return self.rng.choice(best_actions)


@dataclass(frozen=True)
class DQNEpisodeResult:
    """Metrics collected during one DQN episode."""

    steps_completed: int
    total_reward: float
    resources_collected: float
    survival_time: float
    final_energy: float
    agent_survived: bool
    terminated: bool
    average_loss: float
    training_updates: int


@dataclass(frozen=True)
class DQNTrainingEpisode:
    """Record one training episode and its exploration probability."""

    episode_number: int
    epsilon: float
    result: DQNEpisodeResult


@dataclass
class DQNTrainingRun:
    """Collect the trained model, replay buffer and episode results."""

    trainer: DQNTrainer
    replay_buffer: ReplayBuffer
    episodes: list[DQNTrainingEpisode]


@dataclass(frozen=True)
class DQNEvaluationEpisode:
    """Record the result of one evaluation episode."""

    episode_number: int
    result: DQNEpisodeResult


@dataclass
class DQNEvaluationRun:
    """Collect results from evaluating a trained DQN policy."""

    episodes: list[DQNEvaluationEpisode]


def run_dqn_episode(
    simulation: Simulation,
    agent: Agent,
    dqn_agent: DQNAgent,
    trainer: DQNTrainer | None,
    replay_buffer: ReplayBuffer | None,
    episode_steps: int,
    batch_size: int = 32,
    epsilon: float = 0.1,
    fixed_delta_time: float = 1.0 / 60.0,
    state_encoder: StateEncoder | None = None,
    reward_calculator: RewardCalculator | None = None,
    training_enabled: bool = True,
) -> DQNEpisodeResult:
    """Run one DQN episode, optionally updating the network."""

    if not isinstance(simulation, Simulation):
        raise ValueError("simulation must be a Simulation")

    if not isinstance(agent, Agent):
        raise ValueError("agent must be an Agent")

    if not any(existing is agent for existing in simulation.agents):
        raise ValueError("agent must belong to the simulation")

    if not agent.alive:
        raise ValueError("agent must be alive at episode start")

    if not isinstance(dqn_agent, DQNAgent):
        raise ValueError("dqn_agent must be a DQNAgent")

    if not isinstance(training_enabled, bool):
        raise ValueError("training_enabled must be a boolean")

    if training_enabled:
        if not isinstance(trainer, DQNTrainer):
            raise ValueError(
                "trainer must be a DQNTrainer during training"
            )

        if trainer.network is not dqn_agent.network:
            raise ValueError(
                "Agent and trainer must share the online network"
            )

        if not isinstance(replay_buffer, ReplayBuffer):
            raise ValueError(
                "replay_buffer must be a ReplayBuffer during training"
            )

    elif trainer is not None or replay_buffer is not None:
        raise ValueError(
            "trainer and replay_buffer must be None during evaluation"
        )

    if (
        isinstance(episode_steps, bool)
        or not isinstance(episode_steps, int)
        or episode_steps <= 0
    ):
        raise ValueError("episode_steps must be a positive integer")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")

    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not isfinite(epsilon)
        or not 0 <= epsilon <= 1
    ):
        raise ValueError("epsilon must be between 0 and 1")

    encoder = state_encoder or StateEncoder()
    calculator = reward_calculator or RewardCalculator()

    if not isinstance(encoder, StateEncoder):
        raise ValueError("state_encoder must be a StateEncoder")

    if not isinstance(calculator, RewardCalculator):
        raise ValueError("reward_calculator must be a RewardCalculator")

    loop = SimulationLoop(
        simulation=simulation,
        fixed_delta_time=fixed_delta_time,
        autonomous=False,
    )

    initial_resources = agent.resources_collected
    initial_survival_time = agent.survival_time

    total_reward = 0.0
    losses = []
    steps_completed = 0
    training_updates = 0

    for _ in range(episode_steps):
        if not agent.alive:
            break

        perception = simulation.observe_agent(agent)
        state = encoder.encode(perception)

        action = dqn_agent.select_action(state, epsilon)

        decision = create_q_learning_decision(
            action,
            perception,
            boundary_threshold=encoder.boundary_danger_threshold,
        )

        previous_resources = agent.resources_collected
        previous_survival_time = agent.survival_time
        was_alive = agent.alive

        simulation.action_executor.execute(agent, decision)
        updates = loop.advance(fixed_delta_time)

        if updates != 1:
            raise RuntimeError(
                "Expected exactly one simulation update per learning step"
            )

        is_alive = agent.alive

        reward = calculator.calculate(
            previous_resources=previous_resources,
            current_resources=agent.resources_collected,
            previous_survival_time=previous_survival_time,
            current_survival_time=agent.survival_time,
            was_alive=was_alive,
            is_alive=is_alive,
        )

        next_state = (
            encoder.encode(simulation.observe_agent(agent))
            if is_alive
            else None
        )

        experience = Experience(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=not is_alive,
        )

        if training_enabled:
            replay_buffer.add(experience)

            if len(replay_buffer) >= batch_size:
                loss = trainer.train_batch(
                    replay_buffer.sample(batch_size)
                )
                losses.append(loss)
                training_updates += 1

        total_reward += reward
        steps_completed += 1

        if not is_alive:
            break

    return DQNEpisodeResult(
        steps_completed=steps_completed,
        total_reward=total_reward,
        resources_collected=(
            agent.resources_collected - initial_resources
        ),
        survival_time=(
            agent.survival_time - initial_survival_time
        ),
        final_energy=agent.energy,
        agent_survived=agent.alive,
        terminated=not agent.alive,
        average_loss=(
            sum(losses) / len(losses) if losses else 0.0
        ),
        training_updates=training_updates,
    )


def train_dqn(
    trainer: DQNTrainer,
    episode_count: int = 20,
    agents_per_episode: int = 2,
    resources_per_episode: int = 3,
    episode_steps: int = 600,
    batch_size: int = 32,
    replay_capacity: int = 10_000,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int | None = 42,
    epsilon_scheduler: EpsilonScheduler | None = None,
) -> DQNTrainingRun:
    """Train a DQN agent across independent simulation episodes."""

    if not isinstance(trainer, DQNTrainer):
        raise ValueError("trainer must be a DQNTrainer")

    for name, value in (
        ("episode_count", episode_count),
        ("agents_per_episode", agents_per_episode),
        ("episode_steps", episode_steps),
        ("batch_size", batch_size),
        ("replay_capacity", replay_capacity),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")

    if (
        isinstance(resources_per_episode, bool)
        or not isinstance(resources_per_episode, int)
        or resources_per_episode < 0
    ):
        raise ValueError("resources_per_episode must be non-negative")

    if (
        isinstance(fixed_delta_time, bool)
        or not isinstance(fixed_delta_time, (int, float))
        or not isfinite(fixed_delta_time)
        or fixed_delta_time <= 0
    ):
        raise ValueError("fixed_delta_time must be finite and positive")

    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int)
    ):
        raise ValueError("seed must be an integer or None")

    scheduler = epsilon_scheduler or EpsilonScheduler()

    if not isinstance(scheduler, EpsilonScheduler):
        raise ValueError("epsilon_scheduler must be an EpsilonScheduler")

    replay_buffer = ReplayBuffer(
        capacity=replay_capacity,
        seed=seed,
    )

    dqn_agent = DQNAgent(
        network=trainer.network,
        seed=None if seed is None else seed + 1,
    )

    scenarios = create_imitation_episode_scenarios(
        episode_count=episode_count,
        agents_per_episode=agents_per_episode,
        resources_per_episode=resources_per_episode,
        seed=seed,
    )

    world = WorldBounds()
    results = []

    for episode_index, (agents, resources) in enumerate(scenarios):
        episode_seed = (
            None if seed is None else seed + episode_index + 1
        )

        resource_spawner = ResourceSpawner(
            world=world,
            max_active_resources=0,
            seed=episode_seed,
        )

        simulation = Simulation(
            agents=agents,
            resources=resources,
            seed=episode_seed,
            world=world,
            resource_spawner=resource_spawner,
        )

        episode_epsilon = scheduler.current_epsilon

        episode_result = run_dqn_episode(
            simulation=simulation,
            agent=agents[0],
            dqn_agent=dqn_agent,
            trainer=trainer,
            replay_buffer=replay_buffer,
            episode_steps=episode_steps,
            batch_size=batch_size,
            epsilon=episode_epsilon,
        )

        results.append(
            DQNTrainingEpisode(
                episode_number=episode_index + 1,
                epsilon=episode_epsilon,
                result=episode_result,
            )
        )

        scheduler.decay()

    return DQNTrainingRun(
        trainer=trainer,
        replay_buffer=replay_buffer,
        episodes=results,
    )


def evaluate_dqn(
    network: DQNQNetwork,
    episode_count: int = 20,
    agents_per_episode: int = 2,
    resources_per_episode: int = 3,
    episode_steps: int = 600,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int = 10_000,
) -> DQNEvaluationRun:
    """Evaluate a trained DQN policy without modifying its weights."""

    if not isinstance(network, DQNQNetwork):
        raise ValueError("network must be a DQNQNetwork")

    for name, value in (
        ("episode_count", episode_count),
        ("agents_per_episode", agents_per_episode),
        ("episode_steps", episode_steps),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")

    if (
        isinstance(resources_per_episode, bool)
        or not isinstance(resources_per_episode, int)
        or resources_per_episode < 0
    ):
        raise ValueError("resources_per_episode must be non-negative")

    if (
        isinstance(fixed_delta_time, bool)
        or not isinstance(fixed_delta_time, (int, float))
        or not isfinite(fixed_delta_time)
        or fixed_delta_time <= 0
    ):
        raise ValueError("fixed_delta_time must be finite and positive")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    dqn_agent = DQNAgent(
        network=network,
        seed=seed + 1,
    )

    scenarios = create_imitation_episode_scenarios(
        episode_count=episode_count,
        agents_per_episode=agents_per_episode,
        resources_per_episode=resources_per_episode,
        seed=seed,
    )

    world = WorldBounds()
    results = []

    for episode_index, (agents, resources) in enumerate(scenarios):
        episode_seed = seed + episode_index + 1

        resource_spawner = ResourceSpawner(
            world=world,
            max_active_resources=0,
            seed=episode_seed,
        )

        simulation = Simulation(
            agents=agents,
            resources=resources,
            seed=episode_seed,
            world=world,
            resource_spawner=resource_spawner,
        )

        episode_result = run_dqn_episode(
            simulation=simulation,
            agent=agents[0],
            dqn_agent=dqn_agent,
            trainer=None,
            replay_buffer=None,
            episode_steps=episode_steps,
            epsilon=0.0,
            fixed_delta_time=fixed_delta_time,
            training_enabled=False,
        )

        results.append(
            DQNEvaluationEpisode(
                episode_number=episode_index + 1,
                result=episode_result,
            )
        )

    return DQNEvaluationRun(episodes=results)
