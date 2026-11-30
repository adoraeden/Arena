import pytest

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.evolution.reproduction import ReproductionManager
from arena.simulation.engine import Simulation


def create_agent(energy: float = 100.0) -> Agent:
    return Agent(
        position=Vector2D(50, 50),
        velocity=Vector2D(5, 2),
        energy=energy,
        max_energy=100.0,
    )


def test_reproduction_manager_uses_default_configuration() -> None:
    manager = ReproductionManager()

    assert manager.reproduction_energy_threshold == 60.0
    assert manager.reproduction_energy_cost == 30.0


def test_agent_can_reproduce_with_sufficient_energy() -> None:
    manager = ReproductionManager()
    agent = create_agent(energy=80.0)

    assert manager.can_reproduce(agent)


def test_agent_cannot_reproduce_with_insufficient_energy() -> None:
    manager = ReproductionManager()
    agent = create_agent(energy=50.0)

    assert not manager.can_reproduce(agent)


def test_dead_agent_cannot_reproduce() -> None:
    manager = ReproductionManager()
    agent = create_agent(energy=80.0)
    agent.consume_energy(100.0)

    assert not manager.can_reproduce(agent)


def test_reproduction_transfers_energy_to_offspring() -> None:
    manager = ReproductionManager()
    parent = create_agent(energy=80.0)

    offspring = manager.reproduce(parent)

    assert offspring is not None
    assert parent.energy == 50.0
    assert offspring.energy == 30.0


def test_offspring_inherits_movement_characteristics() -> None:
    manager = ReproductionManager()
    parent = create_agent()

    offspring = manager.reproduce(parent)

    assert offspring is not None
    assert offspring.position == parent.position
    assert offspring.velocity == parent.velocity
    assert offspring.radius == parent.radius


def test_offspring_starts_with_no_collected_resources() -> None:
    manager = ReproductionManager()
    parent = create_agent()
    parent.receive_resources(40.0)

    offspring = manager.reproduce(parent)

    assert offspring is not None
    assert offspring.resources_collected == 0.0


def test_offspring_starts_with_zero_survival_time() -> None:
    manager = ReproductionManager()
    parent = create_agent()
    parent.update(10.0)

    offspring = manager.reproduce(parent)

    assert offspring is not None
    assert offspring.survival_time == 0.0


def test_reproduction_does_not_happen_when_ineligible() -> None:
    manager = ReproductionManager()
    parent = create_agent(energy=50.0)

    offspring = manager.reproduce(parent)

    assert offspring is None
    assert parent.energy == 50.0


def test_reproduction_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError):
        ReproductionManager(reproduction_energy_threshold=0.0)


def test_reproduction_rejects_invalid_cost() -> None:
    with pytest.raises(ValueError):
        ReproductionManager(reproduction_energy_cost=0.0)


def test_reproduction_rejects_threshold_below_cost() -> None:
    with pytest.raises(ValueError):
        ReproductionManager(
            reproduction_energy_threshold=20.0,
            reproduction_energy_cost=30.0,
        )


def test_simulation_registers_new_offspring() -> None:
    simulation = Simulation()
    parent = create_agent(energy=80.0)
    simulation.add_agent(parent)

    offspring = simulation.reproduce_agent(parent)

    assert offspring is not None
    assert len(simulation.agents) == 2
    assert simulation.surviving_agent_count == 2


def test_simulation_does_not_register_failed_reproduction() -> None:
    simulation = Simulation()
    parent = create_agent(energy=50.0)
    simulation.add_agent(parent)

    offspring = simulation.reproduce_agent(parent)

    assert offspring is None
    assert len(simulation.agents) == 1


def test_simulation_rejects_parent_from_another_simulation() -> None:
    simulation = Simulation()
    parent = create_agent(energy=80.0)

    with pytest.raises(ValueError):
        simulation.reproduce_agent(parent)


def test_reproduction_can_be_configured() -> None:
    manager = ReproductionManager(
        reproduction_energy_threshold=80.0,
        reproduction_energy_cost=20.0,
    )
    parent = create_agent(energy=90.0)

    offspring = manager.reproduce(parent)

    assert offspring is not None
    assert parent.energy == 70.0
    assert offspring.energy == 20.0
