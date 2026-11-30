
from dataclasses import dataclass, field

from arena.agents.agent import Agent
from arena.simulation.world import WorldBounds


@dataclass
class Simulation:
    """Manage agents and the passage of simulation time."""

    agents: list[Agent] = field(default_factory=list)
    elapsed_time: float = 0.0
    world: WorldBounds = field(default_factory=WorldBounds)

    def add_agent(self, agent: Agent) -> None:
        """Add an agent to the simulation."""
        self.agents.append(agent)

    def update(self, delta_time: float) -> None:
        """Advance the simulation and enforce world boundaries."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        for agent in self.agents:
            agent.update(delta_time)
            self.world.resolve(agent)

        self.elapsed_time += delta_time
