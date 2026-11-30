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


def test_create_application_uses_expected_resource_positions(monkeypatch):
    monkeypatch.setattr("arena.__main__.SimulationWindow", FakeWindow)

    application = create_application()
    simulation = application.runner.simulation_loop.simulation

    positions = [resource.position for resource in simulation.resources]

    assert positions == [
        Vector2D(250, 225),
        Vector2D(380, 330),
        Vector2D(615, 375),
    ]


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
