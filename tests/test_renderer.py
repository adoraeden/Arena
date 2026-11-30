import pygame

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.simulation.engine import Simulation
from arena.visualization.renderer import SimulationRenderer


class FakeWindow:
    def __init__(self):
        self.screen = object()


def test_renderer_draws_agent_at_rounded_position(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append((surface, color, position, radius))

    monkeypatch.setattr(
        pygame.draw,
        "circle",
        fake_draw_circle,
    )

    window = FakeWindow()
    renderer = SimulationRenderer(window)

    simulation = Simulation()
    simulation.add_agent(
        Agent(
            position=Vector2D(200.4, 300.6),
            velocity=Vector2D(0, 0),
        )
    )

    renderer.render(simulation)

    assert len(drawn_circles) == 1
    assert drawn_circles[0][2] == (200, 301)
    assert drawn_circles[0][3] == 8


def test_renderer_draws_all_agents(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(position)

    monkeypatch.setattr(
        pygame.draw,
        "circle",
        fake_draw_circle,
    )

    simulation = Simulation()
    simulation.add_agent(
        Agent(Vector2D(100, 100), Vector2D(0, 0))
    )
    simulation.add_agent(
        Agent(Vector2D(200, 200), Vector2D(0, 0))
    )

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [(100, 100), (200, 200)]


def test_renderer_draws_nothing_for_empty_simulation(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(position)

    monkeypatch.setattr(
        pygame.draw,
        "circle",
        fake_draw_circle,
    )

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(Simulation())

    assert drawn_circles == []



def test_renderer_uses_each_agents_radius(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(radius)

    monkeypatch.setattr(
        pygame.draw,
        "circle",
        fake_draw_circle,
    )

    simulation = Simulation()

    simulation.add_agent(
        Agent(
            position=Vector2D(100, 100),
            velocity=Vector2D(0, 0),
            radius=5,
        )
    )

    simulation.add_agent(
        Agent(
            position=Vector2D(200, 200),
            velocity=Vector2D(0, 0),
            radius=15,
        )
    )

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [5, 15]
