
import pytest

from arena.agents.agent import Agent
from arena.agents.decision import DecisionType
from arena.agents.perception import AgentPerception
from arena.core.vector import Vector2D
from arena.experiments.q_learning_experiment import (
    create_q_learning_decision,
    run_q_learning_episode,
    train_q_learning,
)
from arena.intelligence.reinforcement_learning import (
    EpsilonScheduler,
    QLearning,
    StateEncoder,
)
from arena.resources.resource import Resource
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds


def make_perception(**overrides):
    """Create a reusable agent perception for adapter tests."""
    values = {
        "energy_ratio": 0.8,
        "resource_distance": 0.2,
        "resource_direction_x": 0.6,
        "resource_direction_y": 0.8,
        "agent_distance": 1.0,
        "agent_direction_x": 0.0,
        "agent_direction_y": 0.0,
        "left_boundary_distance": 0.5,
        "right_boundary_distance": 0.5,
        "top_boundary_distance": 0.5,
        "bottom_boundary_distance": 0.5,
    }

    values.update(overrides)
    return AgentPerception(**values)


def create_training_simulation():
    """Create a small deterministic simulation for integration tests."""
    world = WorldBounds()

    agent = Agent(
        position=Vector2D(100.0, 100.0),
        velocity=Vector2D(0.0, 0.0),
    )

    resource = Resource(
        position=Vector2D(120.0, 100.0),
    )

    simulation = Simulation(
        agents=[agent],
        resources=[resource],
        seed=42,
        world=world,
        resource_spawner=ResourceSpawner(
            world=world,
            max_active_resources=0,
            seed=42,
        ),
    )

    return simulation, agent


# --------------------------------------------------
# Action adapter tests
# --------------------------------------------------


def test_seek_resource_creates_movement_towards_resource():
    perception = make_perception()

    decision = create_q_learning_decision(
        DecisionType.SEEK_RESOURCE,
        perception,
    )

    assert decision.action == DecisionType.SEEK_RESOURCE
    assert decision.direction.x == pytest.approx(0.6)
    assert decision.direction.y == pytest.approx(0.8)


def test_avoid_agent_creates_opposite_direction():
    perception = make_perception(
        agent_distance=0.05,
        agent_direction_x=0.6,
        agent_direction_y=0.8,
    )

    decision = create_q_learning_decision(
        DecisionType.AVOID_AGENT,
        perception,
    )

    assert decision.action == DecisionType.AVOID_AGENT
    assert decision.direction.x == pytest.approx(-0.6)
    assert decision.direction.y == pytest.approx(-0.8)


def test_avoid_boundary_moves_inward():
    perception = make_perception(
        left_boundary_distance=0.05,
    )

    decision = create_q_learning_decision(
        DecisionType.AVOID_BOUNDARY,
        perception,
    )

    assert decision.action == DecisionType.AVOID_BOUNDARY
    assert decision.direction.x == pytest.approx(1.0)
    assert decision.direction.y == pytest.approx(0.0)


def test_idle_creates_zero_direction():
    perception = make_perception()

    decision = create_q_learning_decision(
        DecisionType.IDLE,
        perception,
    )

    assert decision.action == DecisionType.IDLE
    assert decision.direction.x == 0.0
    assert decision.direction.y == 0.0


def test_reject_invalid_action():
    with pytest.raises(ValueError):
        create_q_learning_decision(
            "seek_resource",
            make_perception(),
        )


def test_reject_invalid_perception():
    with pytest.raises(ValueError):
        create_q_learning_decision(
            DecisionType.IDLE,
            "invalid perception",
        )


def test_reject_action_without_valid_direction():
    perception = make_perception(
        resource_direction_x=0.0,
        resource_direction_y=0.0,
    )

    with pytest.raises(ValueError):
        create_q_learning_decision(
            DecisionType.SEEK_RESOURCE,
            perception,
        )


def test_reject_invalid_boundary_threshold():
    with pytest.raises(ValueError):
        create_q_learning_decision(
            DecisionType.IDLE,
            make_perception(),
            boundary_threshold=1.5,
        )


# --------------------------------------------------
# Single-episode integration tests
# --------------------------------------------------


def test_q_learning_runs_a_complete_simulation_episode():
    simulation, agent = create_training_simulation()
    learner = QLearning(seed=42)

    result = run_q_learning_episode(
        simulation=simulation,
        agent=agent,
        learner=learner,
        episode_steps=5,
        epsilon=1.0,
    )

    assert result.steps_completed == 5
    assert result.agent_survived is True
    assert result.terminated is False
    assert result.survival_time == pytest.approx(5 / 60)
    assert 0.0 <= result.final_energy <= agent.max_energy


def test_q_learning_updates_table_during_episode():
    simulation, agent = create_training_simulation()
    learner = QLearning(seed=42)

    state = StateEncoder().encode(
        simulation.observe_agent(agent)
    )

    learner.q_table.set_value(
        state,
        DecisionType.SEEK_RESOURCE,
        1.0,
    )

    run_q_learning_episode(
        simulation=simulation,
        agent=agent,
        learner=learner,
        episode_steps=3,
        epsilon=0.0,
    )

    assert learner.q_table.get_value(
        state,
        DecisionType.SEEK_RESOURCE,
    ) != 1.0


def test_q_learning_collects_resources_inside_simulation():
    simulation, agent = create_training_simulation()
    learner = QLearning(seed=42)

    state = StateEncoder().encode(
        simulation.observe_agent(agent)
    )

    learner.q_table.set_value(
        state,
        DecisionType.SEEK_RESOURCE,
        10.0,
    )

    result = run_q_learning_episode(
        simulation=simulation,
        agent=agent,
        learner=learner,
        episode_steps=5,
        epsilon=0.0,
    )

    assert result.resources_collected > 0


def test_q_learning_rejects_zero_episode_steps():
    simulation, agent = create_training_simulation()

    with pytest.raises(ValueError):
        run_q_learning_episode(
            simulation=simulation,
            agent=agent,
            learner=QLearning(seed=42),
            episode_steps=0,
        )


def test_q_learning_rejects_agent_not_in_simulation():
    simulation, _ = create_training_simulation()

    external_agent = Agent(
        position=Vector2D(200.0, 200.0),
        velocity=Vector2D(0.0, 0.0),
    )

    with pytest.raises(ValueError):
        run_q_learning_episode(
            simulation=simulation,
            agent=external_agent,
            learner=QLearning(seed=42),
            episode_steps=5,
        )


# --------------------------------------------------
# Multi-episode training tests
# --------------------------------------------------


def test_training_runs_multiple_episodes():
    results = train_q_learning(
        learner=QLearning(seed=42),
        episode_count=3,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=3,
        seed=42,
    )

    assert len(results) == 3
    assert [item.episode_number for item in results] == [1, 2, 3]

    assert all(
        item.result.steps_completed == 3
        for item in results
    )


def test_training_decays_epsilon_between_episodes():
    scheduler = EpsilonScheduler(
        initial_epsilon=1.0,
        minimum_epsilon=0.1,
        decay_rate=0.5,
    )

    results = train_q_learning(
        learner=QLearning(seed=42),
        episode_count=3,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=2,
        seed=42,
        epsilon_scheduler=scheduler,
    )

    assert [item.epsilon for item in results] == pytest.approx(
        [1.0, 0.5, 0.25]
    )

    assert scheduler.current_epsilon == pytest.approx(0.125)


def test_training_is_reproducible_with_same_seed():
    configuration = {
        "episode_count": 3,
        "agents_per_episode": 1,
        "resources_per_episode": 1,
        "episode_steps": 3,
        "seed": 42,
    }

    first = train_q_learning(
        learner=QLearning(seed=123),
        **configuration,
    )

    second = train_q_learning(
        learner=QLearning(seed=123),
        **configuration,
    )

    assert first == second


def test_training_rejects_zero_episode_count():
    with pytest.raises(ValueError):
        train_q_learning(
            learner=QLearning(seed=42),
            episode_count=0,
        )


def test_training_rejects_zero_agents():
    with pytest.raises(ValueError):
        train_q_learning(
            learner=QLearning(seed=42),
            agents_per_episode=0,
        )


def test_training_rejects_negative_resource_count():
    with pytest.raises(ValueError):
        train_q_learning(
            learner=QLearning(seed=42),
            resources_per_episode=-1,
        )


def test_training_rejects_invalid_seed():
    with pytest.raises(ValueError):
        train_q_learning(
            learner=QLearning(seed=42),
            seed=True,
        )
