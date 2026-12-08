
from dataclasses import dataclass, field

from arena.agents.action import ActionExecutor
from arena.agents.agent import Agent
from arena.agents.decision import AgentDecision, RuleBasedPolicy
from arena.agents.perception import AgentPerception, PerceptionSystem
from arena.agents.policy import AgentPolicy
from arena.analytics.population import PopulationStatistics
from arena.analytics.resources import (
    ResourceAnalytics,
    ResourceAnalyticsSnapshot,
)
from arena.evolution.fitness import FitnessEvaluator
from arena.evolution.generation import GenerationManager
from arena.evolution.reproduction import ReproductionManager
from arena.evolution.selection import (
    SelectionManager,
    TournamentSelectionManager,
)
from arena.resources.resource import Resource, ResourceState
from arena.resources.spawner import ResourceSpawner
from arena.simulation.world import WorldBounds


@dataclass
class Simulation:
    """Manage agents, resources and the passage of simulation time."""

    agents: list[Agent] = field(default_factory=list)
    resources: list[Resource] = field(default_factory=list)
    seed: int | None = None
    elapsed_time: float = 0.0
    world: WorldBounds = field(default_factory=WorldBounds)
    collection_rate: float = 10.0
    energy_consumption_rate: float = 1.0
    energy_per_resource: float = 2.0
    reproduction_manager: ReproductionManager = field(
        default_factory=ReproductionManager
    )
    fitness_evaluator: FitnessEvaluator = field(default_factory=FitnessEvaluator)
    selection_manager: SelectionManager | TournamentSelectionManager = field(
       default_factory=SelectionManager
)
    generation_manager: GenerationManager = field(init=False)
    perception_system: PerceptionSystem = field(default_factory=PerceptionSystem)
    decision_system: AgentPolicy = field(default_factory=RuleBasedPolicy)
    action_executor: ActionExecutor = field(default_factory=ActionExecutor)
    resource_spawner: ResourceSpawner | None = None
    resource_analytics: ResourceAnalytics = field(default_factory=ResourceAnalytics)
    dead_agents: list[Agent] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate configuration and initialize generation management."""
        if self.collection_rate <= 0:
            raise ValueError("Collection rate must be greater than zero.")

        if self.energy_consumption_rate < 0:
            raise ValueError("Energy consumption rate cannot be negative.")

        if self.energy_per_resource < 0:
            raise ValueError("Energy per resource cannot be negative.")

        self.generation_manager = GenerationManager(evaluator=self.fitness_evaluator)

        if self.resource_spawner is None:
            self.resource_spawner = ResourceSpawner(
                world=self.world,
                seed=42 if self.seed is None else self.seed,
            )

        self._archive_dead_agents()

    @property
    def surviving_agent_count(self) -> int:
        """Return the number of living agents in the active population."""
        return sum(1 for agent in self.agents if agent.alive)

    @property
    def dead_agent_count(self) -> int:
        """Return the number of agents in the death history."""
        return len(self.dead_agents) + sum(
            1 for agent in self.agents if not agent.alive
        )

    @property
    def total_resource_count(self) -> int:
        """Return the total number of resource nodes."""
        return len(self.resources)

    @property
    def full_resource_count(self) -> int:
        """Return the number of fully replenished resources."""
        return sum(resource.state == ResourceState.FULL for resource in self.resources)

    @property
    def available_resource_count(self) -> int:
        """Return the number of partially available resources."""
        return sum(
            resource.state == ResourceState.AVAILABLE for resource in self.resources
        )

    @property
    def depleted_resource_count(self) -> int:
        """Return the number of depleted resources."""
        return sum(
            resource.state == ResourceState.DEPLETED for resource in self.resources
        )

    @property
    def total_resource_quantity(self) -> float:
        """Return the combined quantity of all resources."""
        return sum(resource.quantity for resource in self.resources)

    @property
    def average_resource_quantity(self) -> float:
        """Return the average quantity per resource node."""
        if not self.resources:
            return 0.0

        return self.total_resource_quantity / self.total_resource_count

    def add_agent(self, agent: Agent) -> None:
        """Add a living agent or register an already-dead agent."""
        if agent.alive:
            self.agents.append(agent)
        else:
            self.dead_agents.append(agent)

    def add_resource(self, resource: Resource) -> None:
        """Add a resource to the simulation."""
        self.resources.append(resource)

    def observe_agent(self, agent: Agent) -> AgentPerception:
        """Return an observation of the environment from an agent's perspective."""
        if not any(existing is agent for existing in self.agents):
            raise ValueError("Agent must belong to this simulation.")

        return self.perception_system.observe(
            agent=agent,
            agents=self.agents,
            resources=self.resources,
            world=self.world,
        )


    def decide_agent(self, agent: Agent) -> AgentDecision:
        """Choose an action using the agent's current perception."""
        perception = self.observe_agent(agent)

        neural_policy = agent.get_neural_policy()

        if neural_policy is not None:
           return neural_policy.decide(perception)

        return self.decision_system.decide(perception)


    def execute_agent_action(self, agent: Agent) -> AgentDecision:
        """Decide and execute an action for an agent."""
        decision = self.decide_agent(agent)
        self.action_executor.execute(agent, decision)

        return decision

    def update_autonomous(self, delta_time: float) -> None:
        """Run one complete autonomous behaviour cycle."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        decisions = [
            (agent, self.decide_agent(agent))
            for agent in self.agents
            if agent.alive
        ]

        for agent, decision in decisions:
            self.action_executor.execute(agent, decision)

        self.update(delta_time)

    def reproduce_agent(self, parent: Agent) -> Agent | None:
        """Create and register an offspring when its parent is eligible."""
        if parent not in self.agents:
            raise ValueError("Parent must belong to this simulation.")

        offspring = self.reproduction_manager.reproduce(parent)

        if offspring is not None:
            self.add_agent(offspring)

        return offspring

    def select_reproduction_candidates(self) -> list[Agent]:
        """Select living agents according to their fitness scores."""
        return self.selection_manager.select(
            self.agents,
            self.fitness_evaluator,
        )
    def reproduce_selected_candidates(self) -> list[Agent]:
        """Attempt reproduction for each selected candidate."""
        selected_candidates = self.select_reproduction_candidates()
        offspring_created = []

        for parent in selected_candidates:
            offspring = self.reproduce_agent(parent)

            if offspring is not None:
                offspring_created.append(offspring)

        return offspring_created

    def record_generation_statistics(self):
        """Record a snapshot of the complete current and dead population."""
        population = [*self.agents, *self.dead_agents]
        return self.generation_manager.record_statistics(population)

    def advance_generation(self) -> int:
        """Explicitly advance to the next generation."""
        return self.generation_manager.advance_generation()

    def run_generation_cycle(
        self,
    ) -> tuple[PopulationStatistics, list[Agent]]:
        """Record statistics, reproduce selected agents, and advance generation."""
        snapshot = self.record_generation_statistics()
        offspring = self.reproduce_selected_candidates()
        self.advance_generation()

        return snapshot, offspring
    def _collect_resources(self, agent: Agent, delta_time: float) -> float:
        """Collect resources that overlap the agent and return the total harvested."""
        if delta_time == 0:
            return 0.0

        total_harvested = 0.0

        for resource in self.resources:
            if resource.quantity <= 0:
                continue

            distance = agent.position.distance_to(resource.position)
            collection_distance = agent.radius + resource.radius

            if distance <= collection_distance:
                requested_amount = self.collection_rate * delta_time
                harvested = resource.harvest(requested_amount)

                self.resource_analytics.record_harvest(harvested)
                agent.receive_resources(harvested)
                total_harvested += harvested

        return total_harvested

    def _consume_agent_energy(self, agent: Agent, delta_time: float) -> None:
        """Consume energy according to elapsed simulation time."""
        amount = self.energy_consumption_rate * delta_time
        agent.consume_energy(amount)

    def _archive_dead_agents(self) -> None:
        """Move dead agents out of the active population and into its history."""
        newly_dead = [agent for agent in self.agents if not agent.alive]

        if not newly_dead:
            return

        self.dead_agents.extend(newly_dead)
        self.agents[:] = [agent for agent in self.agents if agent.alive]

    def record_resource_analytics(self) -> ResourceAnalyticsSnapshot:
        """Record a snapshot of the current resource environment."""
        return self.resource_analytics.record_snapshot(
            simulation_time=self.elapsed_time,
            resources=self.resources,
        )

    def update(self, delta_time: float) -> None:
        """Advance living agents and update simulation time."""
        if delta_time < 0:
            raise ValueError("Delta time cannot be negative.")

        # Regenerate existing resources before agents interact with them.
        for resource in self.resources:
            regenerated = resource.regenerate(delta_time)
            self.resource_analytics.record_regeneration(regenerated)

        for agent in self.agents:
            if not agent.alive:
                continue

            if self.energy_consumption_rate == 0:
                time_until_energy_death = delta_time
            else:
                time_until_energy_death = (
                    agent.energy / self.energy_consumption_rate
                )

            remaining_lifespan = agent.max_lifespan - agent.age

            active_time = min(
                delta_time,
                time_until_energy_death,
                remaining_lifespan,
            )

            agent.update(active_time)
            self.world.resolve(agent)

            # A lifespan-ending update must not allow further interactions.
            if not agent.alive:
                continue

            harvested = self._collect_resources(agent, active_time)

            self._consume_agent_energy(agent, active_time)

            # Only living agents can convert harvested resources into energy.
            if agent.alive:
                energy_restored = harvested * self.energy_per_resource
                agent.restore_energy(energy_restored)

        # Remove dead agents from active simulation updates.
        self._archive_dead_agents()

        # Advance global simulation time once per update, not once per agent.
        self.elapsed_time += delta_time

        # Resource spawning also advances once per simulation update.
        if self.resource_spawner is not None:
            new_resources = self.resource_spawner.update(
                delta_time=delta_time,
                resources=self.resources,
                agents=self.agents,
            )
            self.resources.extend(new_resources)

            self.resource_analytics.record_spawn(
                sum(resource.quantity for resource in new_resources)
            )
