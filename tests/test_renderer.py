import pygame

from arena.agents.agent import Agent
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation
from arena.simulation.world import WorldBounds
from arena.visualization.renderer import SimulationRenderer


class FakeWindow:
    def __init__(self):
        self.screen = pygame.Surface((1000, 700))


def test_renderer_draws_agent_at_rounded_position(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append((surface, color, position, radius))

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_agent(Agent(Vector2D(200.4, 300.6), Vector2D(0, 0)))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert len(drawn_circles) == 1
    assert drawn_circles[0][2] == (200, 301)
    assert drawn_circles[0][3] == 8


def test_renderer_draws_all_agents(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(position)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_agent(Agent(Vector2D(100, 100), Vector2D(0, 0)))
    simulation.add_agent(Agent(Vector2D(200, 200), Vector2D(0, 0)))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [(100, 100), (200, 200)]


def test_renderer_draws_nothing_for_empty_simulation(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(position)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(Simulation())

    assert drawn_circles == []


def test_renderer_uses_each_agents_radius(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(radius)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_agent(Agent(Vector2D(100, 100), Vector2D(0, 0), radius=5))
    simulation.add_agent(Agent(Vector2D(200, 200), Vector2D(0, 0), radius=15))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [5, 15]


def test_renderer_draws_resources(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append((color, position, radius))

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_resource(Resource(Vector2D(150.4, 200.6), quantity=100, radius=12))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert len(drawn_circles) == 1
    assert drawn_circles[0][1] == (150, 201)
    assert drawn_circles[0][2] == 12
    assert drawn_circles[0][0] == renderer.resource_color


def test_renderer_draws_resources_before_agents(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(color)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_resource(Resource(Vector2D(100, 100)))
    simulation.add_agent(Agent(Vector2D(100, 100), Vector2D(0, 0)))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [
        renderer.resource_color,
        renderer.agent_color,
    ]


def test_renderer_does_not_draw_depleted_resources(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(position)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_resource(Resource(Vector2D(100, 100), quantity=0))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == []


def test_renderer_draws_world_boundary(monkeypatch):
    drawn_rectangles = []

    def fake_draw_rect(surface, color, rectangle, width=0):
        drawn_rectangles.append((surface, color, rectangle, width))

    monkeypatch.setattr(pygame.draw, "rect", fake_draw_rect)

    simulation = Simulation()
    simulation.world = WorldBounds(width=800, height=600)

    window = FakeWindow()
    renderer = SimulationRenderer(window)

    renderer.render(simulation)

    assert len(drawn_rectangles) == 1
    assert drawn_rectangles[0][0] is window.screen
    assert drawn_rectangles[0][1] == renderer.world_color
    assert drawn_rectangles[0][2] == (0, 0, 800, 600)
    assert drawn_rectangles[0][3] == 2


def test_renderer_uses_different_colors_for_living_and_dead_agents(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(color)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()

    living_agent = Agent(
        Vector2D(100, 100),
        Vector2D(0, 0),
    )

    dead_agent = Agent(
        Vector2D(200, 200),
        Vector2D(0, 0),
    )
    dead_agent.alive = False

    simulation.add_agent(living_agent)
    simulation.add_agent(dead_agent)

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [
        renderer.agent_color,
        renderer.dead_agent_color,
    ]


def test_renderer_draws_energy_bar_above_agent(monkeypatch):
    drawn_rectangles = []

    def fake_draw_rect(surface, color, rectangle, width=0):
        drawn_rectangles.append((color, rectangle, width))

    monkeypatch.setattr(pygame.draw, "rect", fake_draw_rect)

    simulation = Simulation()
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        energy=50.0,
        max_energy=100.0,
    )
    simulation.add_agent(agent)

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    # The first rectangle is the world boundary.
    # The next two should be the energy bar background and fill.
    assert len(drawn_rectangles) == 3
    assert drawn_rectangles[1][1] == (88, 85, 24, 4)
    assert drawn_rectangles[2][1] == (88, 85, 12, 4)


def test_renderer_draws_full_energy_bar(monkeypatch):
    drawn_rectangles = []

    def fake_draw_rect(surface, color, rectangle, width=0):
        drawn_rectangles.append(rectangle)

    monkeypatch.setattr(pygame.draw, "rect", fake_draw_rect)

    simulation = Simulation()
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        energy=100.0,
        max_energy=100.0,
    )
    simulation.add_agent(agent)

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_rectangles[-1] == (88, 85, 24, 4)


def test_renderer_draws_empty_energy_bar_for_dead_agent(monkeypatch):
    drawn_rectangles = []

    def fake_draw_rect(surface, color, rectangle, width=0):
        drawn_rectangles.append(rectangle)

    monkeypatch.setattr(pygame.draw, "rect", fake_draw_rect)

    simulation = Simulation()
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        energy=100.0,
        max_energy=100.0,
    )
    agent.alive = False
    simulation.add_agent(agent)

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    # World boundary and energy-bar background only; no filled bar.
    assert len(drawn_rectangles) == 2
    assert drawn_rectangles[-1] == (88, 85, 24, 4)


def test_renderer_uses_green_for_abundant_resources(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(color)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_resource(Resource(Vector2D(100, 100), quantity=80))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [renderer.resource_color]


def test_renderer_uses_yellow_for_low_quantity_resources(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(color)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_resource(Resource(Vector2D(100, 100), quantity=25))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [renderer.low_resource_color]


def test_renderer_uses_different_colors_for_resource_quantities(monkeypatch):
    drawn_circles = []

    def fake_draw_circle(surface, color, position, radius):
        drawn_circles.append(color)

    monkeypatch.setattr(pygame.draw, "circle", fake_draw_circle)

    simulation = Simulation()
    simulation.add_resource(Resource(Vector2D(100, 100), quantity=80))
    simulation.add_resource(Resource(Vector2D(200, 200), quantity=25))

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_circles == [
        renderer.resource_color,
        renderer.low_resource_color,
    ]


def test_renderer_uses_green_for_healthy_agent_energy(monkeypatch):
    drawn_rectangles = []

    def fake_draw_rect(surface, color, rectangle, width=0):
        drawn_rectangles.append((color, rectangle))

    monkeypatch.setattr(pygame.draw, "rect", fake_draw_rect)

    simulation = Simulation()
    simulation.add_agent(
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            energy=80,
            max_energy=100,
        )
    )

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_rectangles[-1][0] == renderer.energy_bar_color


def test_renderer_uses_yellow_for_warning_agent_energy(monkeypatch):
    drawn_rectangles = []

    def fake_draw_rect(surface, color, rectangle, width=0):
        drawn_rectangles.append((color, rectangle))

    monkeypatch.setattr(pygame.draw, "rect", fake_draw_rect)

    simulation = Simulation()
    simulation.add_agent(
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            energy=40,
            max_energy=100,
        )
    )

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_rectangles[-1][0] == renderer.warning_energy_color


def test_renderer_uses_red_for_critical_agent_energy(monkeypatch):
    drawn_rectangles = []

    def fake_draw_rect(surface, color, rectangle, width=0):
        drawn_rectangles.append((color, rectangle))

    monkeypatch.setattr(pygame.draw, "rect", fake_draw_rect)

    simulation = Simulation()
    simulation.add_agent(
        Agent(
            Vector2D(100, 100),
            Vector2D(0, 0),
            energy=20,
            max_energy=100,
        )
    )

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert drawn_rectangles[-1][0] == renderer.critical_energy_color


def test_renderer_displays_agent_resources_collected(monkeypatch):
    rendered_text = []

    class FakeFont:
        def render(self, text, antialias, color):
            rendered_text.append((text, antialias, color))
            return pygame.Surface((50, 15))

    monkeypatch.setattr(
        pygame.font,
        "Font",
        lambda font, size: FakeFont(),
    )

    simulation = Simulation()
    agent = Agent(
        position=Vector2D(100, 100),
        velocity=Vector2D(0, 0),
        resources_collected=30.5,
    )
    simulation.add_agent(agent)

    renderer = SimulationRenderer(FakeWindow())
    renderer.render(simulation)

    assert ("R: 30.5", True, renderer.resource_text_color) in rendered_text
