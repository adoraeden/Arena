
import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.experiments.dqn_experiment import (
    DQNAgent,
    run_dqn_episode,
    train_dqn,
)
from arena.intelligence.dqn import DQNQNetwork, DQNTrainer, ReplayBuffer
from arena.intelligence.reinforcement_learning import (
    EnergyLevel,
    ResourceProximity,
    RLState,
)
from arena.resources.resource import Resource
from arena.resources.spawner import ResourceSpawner
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds


def create_training_simulation():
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


def test_dqn_agent_respects_available_actions():
    network = DQNQNetwork(seed=42)
    agent = DQNAgent(network=network, seed=42)

    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.ABSENT,
        nearby_agent=False,
        boundary_danger=False,
    )

    for _ in range(10):
        assert agent.select_action(state, epsilon=1.0).value == "idle"


def test_dqn_runs_a_simulation_episode():
    simulation, agent = create_training_simulation()

    network = DQNQNetwork(seed=42)
    trainer = DQNTrainer(
        network=network,
        target_sync_interval=10,
    )

    dqn_agent = DQNAgent(network=network, seed=42)
    replay_buffer = ReplayBuffer(capacity=100, seed=42)

    result = run_dqn_episode(
        simulation=simulation,
        agent=agent,
        dqn_agent=dqn_agent,
        trainer=trainer,
        replay_buffer=replay_buffer,
        episode_steps=5,
        batch_size=2,
        epsilon=1.0,
    )

    assert result.steps_completed == 5
    assert result.agent_survived is True
    assert len(replay_buffer) == 5
    assert result.training_updates == 4
    assert result.average_loss >= 0


def test_dqn_trains_across_multiple_episodes():
    trainer = DQNTrainer(
        network=DQNQNetwork(seed=42),
        target_sync_interval=5,
    )

    run = train_dqn(
        trainer=trainer,
        episode_count=2,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=3,
        batch_size=2,
        replay_capacity=100,
        seed=42,
    )

    assert len(run.episodes) == 2
    assert len(run.replay_buffer) == 6
    assert run.trainer.training_steps > 0

    assert [
        episode.episode_number for episode in run.episodes
    ] == [1, 2]


def test_dqn_training_decays_epsilon_between_episodes():
    from arena.intelligence.reinforcement_learning import EpsilonScheduler

    scheduler = EpsilonScheduler(
        initial_epsilon=1.0,
        minimum_epsilon=0.1,
        decay_rate=0.5,
    )

    run = train_dqn(
        trainer=DQNTrainer(network=DQNQNetwork(seed=42)),
        episode_count=3,
        agents_per_episode=1,
        resources_per_episode=1,
        episode_steps=2,
        batch_size=2,
        seed=42,
        epsilon_scheduler=scheduler,
    )

    assert [episode.epsilon for episode in run.episodes] == pytest.approx(
        [1.0, 0.5, 0.25]
    )
