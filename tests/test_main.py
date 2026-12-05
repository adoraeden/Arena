from arena.__main__ import create_application, main
from arena.application import Application
from arena.core.vector import Vector2D
from arena.simulation.runner import SimulationRunner


class FakeWindow:
    def __init__(self):
        self.width = 1200
        self.height = 800


def test_create_application_connects_components(monkeypatch):
    monkeypatch.setattr("arena.__main__.SimulationWindow", FakeWindow)

    application = create_application()

    assert isinstance(application, Application)
    assert isinstance(application.runner, SimulationRunner)
    assert isinstance(application.window, FakeWindow)


def test_create_application_creates_three_agents(monkeypatch):
    monkeypatch.setattr("arena.__main__.SimulationWindow", FakeWindow)

    application = create_application()
    simulation = application.runner.simulation_loop.simulation

    assert len(simulation.agents) == 3


def test_create_application_creates_three_resources(monkeypatch):
    monkeypatch.setattr("arena.__main__.SimulationWindow", FakeWindow)

    application = create_application()
    simulation = application.runner.simulation_loop.simulation

    assert len(simulation.resources) == 3


def test_create_application_uses_fixed_timestep(monkeypatch):
    monkeypatch.setattr("arena.__main__.SimulationWindow", FakeWindow)

    application = create_application()
    simulation_loop = application.runner.simulation_loop

    assert simulation_loop.fixed_delta_time == 0.02


def test_create_application_matches_world_to_window(monkeypatch):
    monkeypatch.setattr("arena.__main__.SimulationWindow", FakeWindow)

    application = create_application()
    simulation = application.runner.simulation_loop.simulation

    assert simulation.world.width == application.window.width
    assert simulation.world.height == application.window.height
    assert simulation.world.width == 1200
    assert simulation.world.height == 800


def test_create_application_uses_reproducible_resource_positions(monkeypatch):
    monkeypatch.setattr("arena.__main__.SimulationWindow", FakeWindow)

    first_application = create_application()
    second_application = create_application()

    first_simulation = first_application.runner.simulation_loop.simulation
    second_simulation = second_application.runner.simulation_loop.simulation

    first_positions = [resource.position for resource in first_simulation.resources]
    second_positions = [resource.position for resource in second_simulation.resources]

    assert first_positions == second_positions


def test_main_runs_application(monkeypatch):
    calls = []

    class FakeApplication:
        def run(self):
            calls.append("run")

    monkeypatch.setattr(
        "arena.__main__.create_application",
        lambda: FakeApplication(),
    )

    main()

    assert calls == ["run"]
