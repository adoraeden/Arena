from dataclasses import dataclass
from math import isfinite

from arena.agents.agent import Agent
from arena.agents.decision import AgentDecision, DecisionType
from arena.agents.perception import AgentPerception
from arena.core.vector import Vector2D
from arena.experiments.imitation_dataset import (
    create_imitation_episode_scenarios,
)
from arena.intelligence.reinforcement_learning import (
    EpsilonScheduler,
    Experience,
    QLearning,
    RewardCalculator,
    StateEncoder,
)
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
from arena.simulation.world import WorldBounds


def create_q_learning_decision(
    action: DecisionType,
    perception: AgentPerception,
    boundary_threshold: float = 0.1,
) -> AgentDecision:
    """Convert a Q-learning action into an executable agent decision."""
    if not isinstance(action, DecisionType):
        raise ValueError("Action must be a valid DecisionType.")

    if not isinstance(perception, AgentPerception):
        raise ValueError("Perception must be an AgentPerception.")

    if (
        isinstance(boundary_threshold, bool)
        or not isinstance(boundary_threshold, (int, float))
        or not isfinite(boundary_threshold)
        or not 0 <= boundary_threshold <= 1
    ):
        raise ValueError("Boundary threshold must be between 0 and 1.")

    if action == DecisionType.SEEK_RESOURCE:
        direction = Vector2D(
            perception.resource_direction_x,
            perception.resource_direction_y,
        )

    elif action == DecisionType.AVOID_AGENT:
        direction = Vector2D(
            -perception.agent_direction_x,
            -perception.agent_direction_y,
        )

    elif action == DecisionType.AVOID_BOUNDARY:
        x_direction = 0.0
        y_direction = 0.0

        if perception.left_boundary_distance <= boundary_threshold:
            x_direction += 1.0

        if perception.right_boundary_distance <= boundary_threshold:
            x_direction -= 1.0

        if perception.top_boundary_distance <= boundary_threshold:
            y_direction += 1.0

        if perception.bottom_boundary_distance <= boundary_threshold:
            y_direction -= 1.0

        direction = Vector2D(x_direction, y_direction).normalized()

    else:
        direction = Vector2D(0.0, 0.0)

    if (
        action != DecisionType.IDLE
        and direction.magnitude() == 0
    ):
        raise ValueError("Selected action has no valid movement direction.")

    return AgentDecision(
        action=action,
        direction=direction,
    )


@dataclass(frozen=True)
class QLearningEpisodeResult:
    """Store the results of one Q-learning simulation episode."""

    steps_completed: int
    total_reward: float
    resources_collected: float
    survival_time: float
    final_energy: float
    agent_survived: bool
    terminated: bool


def run_q_learning_episode(
    simulation: Simulation,
    agent: Agent,
    learner: QLearning,
    episode_steps: int,
    fixed_delta_time: float = 1.0 / 60.0,
    epsilon: float = 0.1,
    state_encoder: StateEncoder | None = None,
    reward_calculator: RewardCalculator | None = None,
) -> QLearningEpisodeResult:
    """Train a Q-learning agent through one simulation episode."""
    if not isinstance(simulation, Simulation):
        raise ValueError("Simulation must be a Simulation instance.")

    if not isinstance(agent, Agent):
        raise ValueError("Agent must be an Agent instance.")

    if not any(existing is agent for existing in simulation.agents):
        raise ValueError("Agent must belong to the simulation.")

    if not agent.alive:
        raise ValueError("Training agent must be alive at episode start.")

    if not isinstance(learner, QLearning):
        raise ValueError("Learner must be a QLearning instance.")

    if (
        isinstance(episode_steps, bool)
        or not isinstance(episode_steps, int)
        or episode_steps <= 0
    ):
        raise ValueError("Episode steps must be a positive integer.")

    if (
        isinstance(fixed_delta_time, bool)
        or not isinstance(fixed_delta_time, (int, float))
        or not isfinite(fixed_delta_time)
        or fixed_delta_time <= 0
    ):
        raise ValueError("Fixed delta time must be finite and positive.")

    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not isfinite(epsilon)
        or not 0 <= epsilon <= 1
    ):
        raise ValueError("Epsilon must be between 0 and 1.")

    encoder = state_encoder or StateEncoder()
    calculator = reward_calculator or RewardCalculator()

    if not isinstance(encoder, StateEncoder):
        raise ValueError("State encoder must be a StateEncoder.")

    if not isinstance(calculator, RewardCalculator):
        raise ValueError("Reward calculator must be a RewardCalculator.")

    loop = SimulationLoop(
        simulation=simulation,
        fixed_delta_time=fixed_delta_time,
        autonomous=False,
    )

    initial_resources = agent.resources_collected
    initial_survival_time = agent.survival_time

    total_reward = 0.0
    steps_completed = 0

    for _ in range(episode_steps):
        if not agent.alive:
            break

        # 1. Observe the current environment.
        perception = simulation.observe_agent(agent)

        # 2. Convert the observation into a discrete RL state.
        state = encoder.encode(perception)

        # 3. Select an action using exploration or exploitation.
        action = learner.select_action(state, epsilon)

        # 4. Convert the action into a simulation decision.
        decision = create_q_learning_decision(
            action,
            perception,
            boundary_threshold=encoder.boundary_danger_threshold,
        )

        previous_resources = agent.resources_collected
        previous_survival_time = agent.survival_time
        was_alive = agent.alive

        # 5. Execute the action and advance exactly one simulation step.
        simulation.action_executor.execute(agent, decision)
        updates = loop.advance(fixed_delta_time)

        if updates != 1:
            raise RuntimeError(
                "Expected exactly one simulation update per learning step."
            )

        # 6. Calculate the reward from the actual outcome.
        is_alive = agent.alive

        reward = calculator.calculate(
            previous_resources=previous_resources,
            current_resources=agent.resources_collected,
            previous_survival_time=previous_survival_time,
            current_survival_time=agent.survival_time,
            was_alive=was_alive,
            is_alive=is_alive,
        )

        # 7. Observe the next state, unless the agent has died.
        next_state = (
            encoder.encode(simulation.observe_agent(agent))
            if is_alive
            else None
        )

        # 8. Record the experience.
        experience = Experience(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=not is_alive,
        )

        # 9. Update the Q-table using the new experience.
        learner.update(experience)

        total_reward += reward
        steps_completed += 1

        if not is_alive:
            break

    return QLearningEpisodeResult(
        steps_completed=steps_completed,
        total_reward=total_reward,
        resources_collected=agent.resources_collected - initial_resources,
        survival_time=agent.survival_time - initial_survival_time,
        final_energy=agent.energy,
        agent_survived=agent.alive,
        terminated=not agent.alive,
    )


@dataclass(frozen=True)
class QLearningTrainingEpisode:
    """Record one episode's metrics and exploration probability."""

    episode_number: int
    epsilon: float
    result: QLearningEpisodeResult


def train_q_learning(
    learner: QLearning,
    episode_count: int = 20,
    agents_per_episode: int = 2,
    resources_per_episode: int = 3,
    episode_steps: int = 600,
    fixed_delta_time: float = 1.0 / 60.0,
    seed: int | None = 42,
    epsilon_scheduler: EpsilonScheduler | None = None,
    state_encoder: StateEncoder | None = None,
    reward_calculator: RewardCalculator | None = None,
) -> list[QLearningTrainingEpisode]:
    """Train one Q-learning agent across independent simulation episodes."""
    if not isinstance(learner, QLearning):
        raise ValueError("Learner must be a QLearning instance.")

    for name, value in (
        ("Episode count", episode_count),
        ("Agents per episode", agents_per_episode),
        ("Episode steps", episode_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")

    if (
        isinstance(resources_per_episode, bool)
        or not isinstance(resources_per_episode, int)
        or resources_per_episode < 0
    ):
        raise ValueError("Resources per episode must be a non-negative integer.")

    if (
        isinstance(fixed_delta_time, bool)
        or not isinstance(fixed_delta_time, (int, float))
        or not isfinite(fixed_delta_time)
        or fixed_delta_time <= 0
    ):
        raise ValueError("Fixed delta time must be finite and positive.")

    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int)
    ):
        raise ValueError("Seed must be an integer or None.")

    scheduler = (
        epsilon_scheduler
        if epsilon_scheduler is not None
        else EpsilonScheduler()
    )

    encoder = state_encoder if state_encoder is not None else StateEncoder()
    calculator = (
        reward_calculator
        if reward_calculator is not None
        else RewardCalculator()
    )

    if not isinstance(scheduler, EpsilonScheduler):
        raise ValueError("Epsilon scheduler must be an EpsilonScheduler.")

    if not isinstance(encoder, StateEncoder):
        raise ValueError("State encoder must be a StateEncoder.")

    if not isinstance(calculator, RewardCalculator):
        raise ValueError("Reward calculator must be a RewardCalculator.")

    scenarios = create_imitation_episode_scenarios(
        episode_count=episode_count,
        agents_per_episode=agents_per_episode,
        resources_per_episode=resources_per_episode,
        seed=seed,
    )

    training_results = []
    world = WorldBounds()

    for episode_index, (agents, resources) in enumerate(scenarios):
        episode_seed = (
            None if seed is None else seed + episode_index + 1
        )

        # Prevent automatic resource spawning so each episode
        # follows its explicitly generated starting scenario.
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

        # The first agent learns; the other agents remain part
        # of the environment without making their own decisions.
        learning_agent = agents[0]

        # Keep epsilon constant throughout this episode.
        episode_epsilon = scheduler.current_epsilon

        result = run_q_learning_episode(
            simulation=simulation,
            agent=learning_agent,
            learner=learner,
            episode_steps=episode_steps,
            fixed_delta_time=fixed_delta_time,
            epsilon=episode_epsilon,
            state_encoder=encoder,
            reward_calculator=calculator,
        )

        training_results.append(
            QLearningTrainingEpisode(
                episode_number=episode_index + 1,
                epsilon=episode_epsilon,
                result=result,
            )
        )

        # Reduce exploration for the next episode.
        scheduler.decay()

    return training_results
