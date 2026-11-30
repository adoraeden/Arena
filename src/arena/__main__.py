from arena.agents.agent import Agent
from arena.application import Application
from arena.core.vector import Vector2D
from arena.resources.resource import Resource
from arena.simulation.engine import Simulation
from arena.simulation.loop import SimulationLoop
from arena.simulation.runner import SimulationRunner
from arena.simulation.world import WorldBounds
from arena.visualization.renderer import SimulationRenderer
from arena.visualization.window import SimulationWindow


def create_application() -> Application:
    """Create and connect the initial ARENA components."""

    window = SimulationWindow()

    world = WorldBounds(
        width=window.width,
        height=window.height,
    )

    simulation = Simulation(world=world)

    simulation.add_agent(
        Agent(
            position=Vector2D(200, 200),
            velocity=Vector2D(40, 20),
        )
    )

    simulation.add_agent(
        Agent(
            position=Vector2D(400, 300),
            velocity=Vector2D(-20, 30),
        )
    )

    simulation.add_agent(
        Agent(
            position=Vector2D(600, 400),
            velocity=Vector2D(15, -25),
        )
    )

    simulation.add_resource(Resource(position=Vector2D(250, 225)))

    simulation.add_resource(Resource(position=Vector2D(380, 330)))

    simulation.add_resource(Resource(position=Vector2D(615, 375)))

    simulation_loop = SimulationLoop(
        simulation=simulation,
        fixed_delta_time=0.02,
    )

    runner = SimulationRunner(
        simulation_loop=simulation_loop,
    )

    renderer = SimulationRenderer(window)

    return Application(
        window=window,
        runner=runner,
        renderer=renderer,
    )


def main() -> None:
    """Launch ARENA."""
    application = create_application()
    application.run()


if __name__ == "__main__":
    main()
