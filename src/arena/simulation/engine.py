from dataclasses import dataclass, field

from arena.agents.agent import Agent
from arena.resources.resource import Resource
from arena.simulation.world import WorldBounds


@dataclass
class Simulation:
    """Manage agents, resources and the passage of simulation time."""

    agents: list[Agent] = field(default_factory=list)
    resources: list[Resource] = field(default_factory=list)
    elapsed_time: float = 0.0
    world: WorldBounds = field(default_factory=WorldBounds)
    collection_rate: float = 10.0

    def __post_init__(self) -> None:
        """Validate simulation configuration."""
        if self.collection_rate <= 0:
            raise ValueError("Collection rate must be greater than zero.")

    def add_agent(self, agent: Agent) -> None:
        """Add an agent to the simulation."""
        self.agents.append(agent)

    def add_resource(self, resource: Resource) -> None:
        """Add a resource to the simulation."""
        self.resources.append(resource)

    def _collect_resources(self, agent: Agent, delta_time: float) -> None:
        """Collect resources that overlap the agent."""
        if delta_time == 0:
            return

        for resource in self.resources:
            if resource.quantity <= 0:
                continue

            distance = agent.position.distance_to(resource.position)
            collection_distance = agent.radius + resource.radius

            if distance <= collection_distance:
                requested_amount = self.collection_rate * delta_time
                harvested = resource.harvest(requested_amount)
                agent.receive_resources(harvested)

    def update(self, delta_time: float) -> None:
        """Advance agents, collect resources and enforce boundaries."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        for agent in self.agents:
            agent.update(delta_time)
            self.world.resolve(agent)
            self._collect_resources(agent, delta_time)

        self.elapsed_time += delta_time
