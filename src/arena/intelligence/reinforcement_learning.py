import random
from dataclasses import dataclass, field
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


@dataclass
class QTable:
    """Store action-value estimates for discrete agent states."""

    initial_value: float = 0.0
    _values: dict[RLState, dict[DecisionType, float]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Validate the initial Q-value."""
        if (
            isinstance(self.initial_value, bool)
            or not isinstance(self.initial_value, (int, float))
            or not isfinite(self.initial_value)
        ):
            raise ValueError("Initial Q-value must be a finite number.")

        self.initial_value = float(self.initial_value)

    def _get_row(self, state: RLState) -> dict[DecisionType, float]:
        """Return the Q-values for a state, creating them when necessary."""
        if not isinstance(state, RLState):
            raise ValueError("State must be an RLState.")

        if state not in self._values:
            self._values[state] = {
                action: self.initial_value
                for action in DecisionType
            }

        return self._values[state]

    def get_value(
        self,
        state: RLState,
        action: DecisionType,
    ) -> float:
        """Return the estimated value of an action in a state."""
        if not isinstance(action, DecisionType):
            raise ValueError("Action must be a valid DecisionType.")

        return self._get_row(state)[action]

    def set_value(
        self,
        state: RLState,
        action: DecisionType,
        value: float,
    ) -> None:
        """Update the estimated value of a state-action pair."""
        if not isinstance(action, DecisionType):
            raise ValueError("Action must be a valid DecisionType.")

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
        ):
            raise ValueError("Q-value must be a finite number.")

        self._get_row(state)[action] = float(value)


    def get_values(self, state: RLState) -> dict[DecisionType, float]:
        """Return a copy of all action values for a state."""
        return self._get_row(state).copy()

    def peek_values(self, state: RLState) -> dict[DecisionType, float]:
        """Read action values without creating or modifying a state."""
        if not isinstance(state, RLState):
            raise ValueError("State must be an RLState.")

        values = self._values.get(state)

        if values is None:
            return {
                action: self.initial_value
                for action in DecisionType
            }

        return values.copy()

    def get_entries(self) -> dict[RLState, dict[DecisionType, float]]:
        """Return a copy of all stored state-action values."""
        return {
            state: values.copy()
            for state, values in self._values.items()
        }
  
@dataclass
class QLearning:
    """Learn action values using tabular Q-learning."""

    learning_rate: float = 0.1
    discount_factor: float = 0.99
    q_table: QTable = field(default_factory=QTable)
    seed: int | None = None
    rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the learning configuration."""
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, (int, float))
            or not isfinite(self.learning_rate)
            or not 0 < self.learning_rate <= 1
        ):
            raise ValueError("Learning rate must be between 0 and 1.")

        if (
            isinstance(self.discount_factor, bool)
            or not isinstance(self.discount_factor, (int, float))
            or not isfinite(self.discount_factor)
            or not 0 <= self.discount_factor <= 1
        ):
            raise ValueError("Discount factor must be between 0 and 1.")

        if not isinstance(self.q_table, QTable):
            raise ValueError("Q-table must be a QTable instance.")

        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
        ):
            raise ValueError("Seed must be an integer or None.")

        self.learning_rate = float(self.learning_rate)
        self.discount_factor = float(self.discount_factor)
        self.rng = random.Random(self.seed)

    @staticmethod
    def available_actions(state: RLState) -> tuple[DecisionType, ...]:
        """Return the actions available in a given state."""
        if not isinstance(state, RLState):
            raise ValueError("State must be an RLState.")

        available = {DecisionType.IDLE}

        if state.resource != ResourceProximity.ABSENT:
            available.add(DecisionType.SEEK_RESOURCE)

        if state.nearby_agent:
            available.add(DecisionType.AVOID_AGENT)

        if state.boundary_danger:
            available.add(DecisionType.AVOID_BOUNDARY)

        return tuple(
            action for action in DecisionType if action in available
        )

    def select_action(
        self,
        state: RLState,
        epsilon: float = 0.1,
    ) -> DecisionType:
        """Select an action using epsilon-greedy exploration."""
        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, (int, float))
            or not isfinite(epsilon)
            or not 0 <= epsilon <= 1
        ):
            raise ValueError("Epsilon must be between 0 and 1.")

        available_actions = self.available_actions(state)

        # Explore: choose a random available action.
        if self.rng.random() < epsilon:
            return self.rng.choice(available_actions)

        # Exploit: choose an action with the highest Q-value.
        action_values = self.q_table.get_values(state)

        highest_value = max(
            action_values[action]
            for action in available_actions
        )

        best_actions = [
            action
            for action in available_actions
            if action_values[action] == highest_value
        ]

        return self.rng.choice(best_actions)

    def select_greedy_action(self, state: RLState) -> DecisionType:
        """Select the highest-valued available action without exploration."""
        available_actions = self.available_actions(state)
        values = self.q_table.peek_values(state)

        highest_value = max(
            values[action]
            for action in available_actions
        )

        # Resolve ties consistently using the available-action order.
        return next(
            action
            for action in available_actions
            if values[action] == highest_value
        )

    def update(self, experience: Experience) -> float:
        """Update and return the Q-value for an observed experience."""
        if not isinstance(experience, Experience):
            raise ValueError("Experience must be an Experience instance.")

        current_actions = self.available_actions(experience.state)

        if experience.action not in current_actions:
            raise ValueError("The recorded action is unavailable in its state.")

        old_value = self.q_table.get_value(
            experience.state,
            experience.action,
        )

        future_value = 0.0

        if not experience.terminated:
            next_actions = self.available_actions(experience.next_state)

            future_value = max(
                self.q_table.get_value(experience.next_state, action)
                for action in next_actions
            )

        target = (
            experience.reward
            + self.discount_factor * future_value
        )

        updated_value = old_value + self.learning_rate * (
            target - old_value
        )

        self.q_table.set_value(
            experience.state,
            experience.action,
            updated_value,
        )

        return updated_value


@dataclass
class EpsilonScheduler:
    """Gradually reduce exploration during training."""

    initial_epsilon: float = 1.0
    minimum_epsilon: float = 0.05
    decay_rate: float = 0.99
    current_epsilon: float = field(init=False)

    def __post_init__(self) -> None:
        """Validate exploration settings."""
        values = (
            self.initial_epsilon,
            self.minimum_epsilon,
            self.decay_rate,
        )

        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError("Epsilon settings must be finite numbers.")

        if not 0 <= self.minimum_epsilon <= self.initial_epsilon <= 1:
            raise ValueError(
                "Epsilon values must satisfy 0 <= minimum <= initial <= 1."
            )

        if not 0 < self.decay_rate < 1:
            raise ValueError("Decay rate must be between 0 and 1.")

        self.initial_epsilon = float(self.initial_epsilon)
        self.minimum_epsilon = float(self.minimum_epsilon)
        self.decay_rate = float(self.decay_rate)

        self.current_epsilon = self.initial_epsilon

    def decay(self) -> float:
        """Reduce epsilon without crossing its minimum value."""
        self.current_epsilon = max(
            self.minimum_epsilon,
            self.current_epsilon * self.decay_rate,
        )

        return self.current_epsilon
