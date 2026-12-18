from dataclasses import dataclass
from enum import Enum
from math import hypot, isfinite

from arena.agents.decision import DecisionType
from arena.agents.perception import AgentPerception


class EnergyLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ResourceProximity(Enum):
    ABSENT = "absent"
    NEARBY = "nearby"
    FAR = "far"


@dataclass(frozen=True)
class RLState:
    """Represent a simplified state for tabular reinforcement learning."""

    energy: EnergyLevel
    resource: ResourceProximity
    nearby_agent: bool
    boundary_danger: bool


@dataclass(frozen=True)
class StateEncoder:
    """Convert continuous agent observations into discrete states."""

    low_energy_threshold: float = 1 / 3
    high_energy_threshold: float = 2 / 3
    near_resource_threshold: float = 0.25
    nearby_agent_threshold: float = 0.1
    boundary_danger_threshold: float = 0.1

    def __post_init__(self) -> None:
        """Validate the state classification thresholds."""
        if not (
            0 < self.low_energy_threshold
            < self.high_energy_threshold
            < 1
        ):
            raise ValueError("Energy thresholds must be ordered between 0 and 1.")

        if not 0 < self.near_resource_threshold <= 1:
            raise ValueError("Resource threshold must be between 0 and 1.")

        if not 0 <= self.nearby_agent_threshold <= 1:
            raise ValueError("Agent threshold must be between 0 and 1.")

        if not 0 <= self.boundary_danger_threshold <= 1:
            raise ValueError("Boundary threshold must be between 0 and 1.")

    def encode(self, perception: AgentPerception) -> RLState:
        """Convert an agent's perception into a discrete RL state."""
        energy_ratio = perception.energy_ratio

        if not 0 <= energy_ratio <= 1:
            raise ValueError("Energy ratio must be between 0 and 1.")

        if energy_ratio <= self.low_energy_threshold:
            energy = EnergyLevel.LOW
        elif energy_ratio <= self.high_energy_threshold:
            energy = EnergyLevel.MEDIUM
        else:
            energy = EnergyLevel.HIGH

        resource_direction_exists = (
            perception.resource_direction_x != 0
            or perception.resource_direction_y != 0
        )

        resource_absent = (
            perception.resource_distance == 1.0
            and not resource_direction_exists
        )

        if resource_absent:
            resource = ResourceProximity.ABSENT
        elif perception.resource_distance <= self.near_resource_threshold:
            resource = ResourceProximity.NEARBY
        else:
            resource = ResourceProximity.FAR

        nearby_agent = (
            perception.agent_distance <= self.nearby_agent_threshold
            and hypot(
                perception.agent_direction_x,
                perception.agent_direction_y,
            ) > 0
        )

        boundary_danger = min(
            perception.left_boundary_distance,
            perception.right_boundary_distance,
            perception.top_boundary_distance,
            perception.bottom_boundary_distance,
        ) <= self.boundary_danger_threshold

        return RLState(
            energy=energy,
            resource=resource,
            nearby_agent=nearby_agent,
            boundary_danger=boundary_danger,
        )


@dataclass(frozen=True)
class RewardCalculator:
    """Calculate rewards from an agent's change in performance."""

    resource_weight: float = 1.0
    survival_weight: float = 1.0
    death_penalty: float = 10.0

    def __post_init__(self) -> None:
        """Validate reward configuration."""
        weights = (
            self.resource_weight,
            self.survival_weight,
            self.death_penalty,
        )

        for weight in weights:
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or weight < 0
            ):
                raise ValueError("Reward weights must be finite and non-negative.")

    def calculate(
        self,
        previous_resources: float,
        current_resources: float,
        previous_survival_time: float,
        current_survival_time: float,
        was_alive: bool,
        is_alive: bool,
    ) -> float:
        """Calculate the reward earned during one simulation transition."""
        if not isinstance(was_alive, bool) or not isinstance(is_alive, bool):
            raise ValueError("Agent life states must be boolean.")

        if not was_alive and is_alive:
            raise ValueError("A dead agent cannot become alive again.")

        measurements = (
            previous_resources,
            current_resources,
            previous_survival_time,
            current_survival_time,
        )

        for measurement in measurements:
            if (
                isinstance(measurement, bool)
                or not isinstance(measurement, (int, float))
                or not isfinite(measurement)
                or measurement < 0
            ):
                raise ValueError(
                    "Agent measurements must be finite and non-negative."
                )

        if current_resources < previous_resources:
            raise ValueError("Collected resources cannot decrease.")

        if current_survival_time < previous_survival_time:
            raise ValueError("Survival time cannot decrease.")

        resource_gain = current_resources - previous_resources
        survival_gain = current_survival_time - previous_survival_time

        death_cost = (
            self.death_penalty
            if was_alive and not is_alive
            else 0.0
        )

        reward = (
            resource_gain * self.resource_weight
            + survival_gain * self.survival_weight
            - death_cost
        )

        return float(reward)


@dataclass(frozen=True)
class Experience:
    """Record one state-action-reward transition."""

    state: RLState
    action: DecisionType
    reward: float
    next_state: RLState | None
    terminated: bool

    def __post_init__(self) -> None:
        """Validate the recorded experience."""
        if not isinstance(self.state, RLState):
            raise ValueError("Current state must be an RLState.")

        if not isinstance(self.action, DecisionType):
            raise ValueError("Action must be a valid DecisionType.")

        if not isinstance(self.terminated, bool):
            raise ValueError("Terminated must be a boolean.")

        if (
            isinstance(self.reward, bool)
            or not isinstance(self.reward, (int, float))
        ):
            raise ValueError("Reward must be a finite number.")

        try:
            reward = float(self.reward)
        except (ValueError, OverflowError) as error:
            raise ValueError("Reward must be a finite number.") from error

        if not isfinite(reward):
            raise ValueError("Reward must be a finite number.")

        object.__setattr__(self, "reward", reward)

        if self.next_state is not None and not isinstance(
            self.next_state, RLState
        ):
            raise ValueError("Next state must be an RLState or None.")

        if self.terminated and self.next_state is not None:
            raise ValueError(
                "A terminated experience cannot have a next state."
            )

        if not self.terminated and self.next_state is None:
            raise ValueError(
                "A non-terminated experience must have a next state."
            )


