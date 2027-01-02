
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from arena.agents.decision import DecisionType
from arena.intelligence.backpropagation import calculate_dqn_gradients
from arena.intelligence.optimizer import GradientDescent
from arena.intelligence.reinforcement_learning import (
    EnergyLevel,
    Experience,
    QLearning,
    ResourceProximity,
    RLState,
)


class DQNStateEncoder:
    """Convert discrete reinforcement-learning states into numerical arrays."""

    ENERGY_ENCODING = {
        EnergyLevel.LOW: [1.0, 0.0, 0.0],
        EnergyLevel.MEDIUM: [0.0, 1.0, 0.0],
        EnergyLevel.HIGH: [0.0, 0.0, 1.0],
    }

    RESOURCE_ENCODING = {
        ResourceProximity.ABSENT: [1.0, 0.0, 0.0],
        ResourceProximity.NEARBY: [0.0, 1.0, 0.0],
        ResourceProximity.FAR: [0.0, 0.0, 1.0],
    }

    def encode(self, state: RLState) -> np.ndarray:
        if not isinstance(state, RLState):
            raise ValueError("state must be an RLState")

        if not isinstance(state.energy, EnergyLevel):
            raise ValueError("state.energy must be an EnergyLevel")

        if not isinstance(state.resource, ResourceProximity):
            raise ValueError(
                "state.resource must be a ResourceProximity"
            )

        if type(state.nearby_agent) is not bool:
            raise ValueError("state.nearby_agent must be a boolean")

        if type(state.boundary_danger) is not bool:
            raise ValueError("state.boundary_danger must be a boolean")

        energy_values = self.ENERGY_ENCODING[state.energy]
        resource_values = self.RESOURCE_ENCODING[state.resource]

        nearby_agent = float(state.nearby_agent)
        boundary_danger = float(state.boundary_danger)

        encoded_state = np.array(
            energy_values
            + resource_values
            + [nearby_agent, boundary_danger],
            dtype=np.float32,
        )

        return encoded_state


@dataclass
class DQNQNetwork:
    """Estimate action-value (Q) values from encoded states."""

    hidden_size: int = 16
    seed: int | None = None

    INPUT_SIZE = 8
    OUTPUT_SIZE = 4

    ACTION_ORDER = (
        DecisionType.SEEK_RESOURCE,
        DecisionType.AVOID_AGENT,
        DecisionType.AVOID_BOUNDARY,
        DecisionType.IDLE,
    )

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        rng = np.random.default_rng(self.seed)

        # Xavier uniform initialization.
        input_limit = np.sqrt(
            6 / (self.INPUT_SIZE + self.hidden_size)
        )
        output_limit = np.sqrt(
            6 / (self.hidden_size + self.OUTPUT_SIZE)
        )

        self.weights_input_hidden = rng.uniform(
            -input_limit,
            input_limit,
            (self.hidden_size, self.INPUT_SIZE),
        )

        self.bias_hidden = np.zeros(
            self.hidden_size,
            dtype=np.float32,
        )

        self.weights_hidden_output = rng.uniform(
            -output_limit,
            output_limit,
            (self.OUTPUT_SIZE, self.hidden_size),
        )

        self.bias_output = np.zeros(
            self.OUTPUT_SIZE,
            dtype=np.float32,
        )

    def forward(self, inputs: np.ndarray) -> np.ndarray:
        q_values, _ = self.forward_with_cache(inputs)
        return q_values

    def forward_with_cache(
        self,
        inputs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        inputs = np.asarray(inputs, dtype=np.float32)

        if inputs.shape != (self.INPUT_SIZE,):
            raise ValueError(
                f"Expected input shape ({self.INPUT_SIZE},), "
                f"got {inputs.shape}"
            )

        if not np.all(np.isfinite(inputs)):
            raise ValueError("inputs must contain finite values")

        hidden_values = np.tanh(
            self.weights_input_hidden @ inputs + self.bias_hidden
        )

        # Linear output: Q-values are not restricted to [-1, 1].
        q_values = (
            self.weights_hidden_output @ hidden_values
            + self.bias_output
        )

        return q_values, hidden_values

    def copy_weights_from(self, source: DQNQNetwork) -> None:
        """Copy all parameters from another DQN network."""
        if not isinstance(source, DQNQNetwork):
            raise ValueError("source must be a DQNQNetwork")

        if self.hidden_size != source.hidden_size:
            raise ValueError(
                "Networks must have the same hidden size"
            )

        np.copyto(
            self.weights_input_hidden,
            source.weights_input_hidden,
        )
        np.copyto(
            self.bias_hidden,
            source.bias_hidden,
        )
        np.copyto(
            self.weights_hidden_output,
            source.weights_hidden_output,
        )
        np.copyto(
            self.bias_output,
            source.bias_output,
        )


@dataclass(frozen=True)
class DQNTargetCalculator:
    """Calculate learning targets from observed experiences."""

    discount_factor: float = 0.99

    def __post_init__(self) -> None:
        if (
            isinstance(self.discount_factor, bool)
            or not isinstance(self.discount_factor, (int, float))
            or not np.isfinite(self.discount_factor)
            or not 0 <= self.discount_factor <= 1
        ):
            raise ValueError(
                "Discount factor must be between 0 and 1."
            )

    def calculate(
        self,
        experience: Experience,
        next_q_values: np.ndarray | None = None,
    ) -> float:
        if not isinstance(experience, Experience):
            raise ValueError("experience must be an Experience")

        if experience.terminated:
            if next_q_values is not None:
                raise ValueError(
                    "Terminal experiences must not have next Q-values."
                )

            return experience.reward

        if next_q_values is None:
            raise ValueError(
                "Next Q-values are required for non-terminal experiences."
            )

        next_q_values = np.asarray(
            next_q_values,
            dtype=np.float64,
        )

        if next_q_values.shape != (4,):
            raise ValueError("next_q_values must have shape (4,)")

        if not np.all(np.isfinite(next_q_values)):
            raise ValueError("Next Q-values must be finite.")

        available_actions = QLearning.available_actions(
            experience.next_state
        )

        action_indices = [
            DQNQNetwork.ACTION_ORDER.index(action)
            for action in available_actions
        ]

        best_future_value = float(
            np.max(next_q_values[action_indices])
        )

        return float(
            experience.reward
            + self.discount_factor * best_future_value
        )


@dataclass(frozen=True)
class DQNLossCalculator:
    """Calculate the squared TD error for a selected action."""

    def calculate(
        self,
        q_values: np.ndarray,
        target: float,
        action_index: int,
    ) -> float:
        q_values = np.asarray(q_values, dtype=np.float64)

        if q_values.shape != (DQNQNetwork.OUTPUT_SIZE,):
            raise ValueError("q_values must have shape (4,)")

        if not np.all(np.isfinite(q_values)):
            raise ValueError("q_values must contain finite values")

        if (
            isinstance(target, bool)
            or not isinstance(
                target,
                (int, float, np.integer, np.floating),
            )
            or not np.isfinite(target)
        ):
            raise ValueError("target must be a finite number")

        if (
            isinstance(action_index, bool)
            or not isinstance(action_index, int)
            or not 0 <= action_index < DQNQNetwork.OUTPUT_SIZE
        ):
            raise ValueError("action_index must be between 0 and 3")

        predicted_q = q_values[action_index]
        td_error = float(target - predicted_q)

        return td_error**2



@dataclass
class DQNTrainer:
    """Coordinate DQN training updates."""

    network: DQNQNetwork
    learning_rate: float = 0.01
    discount_factor: float = 0.99
    target_sync_interval: int = 100

    target_network: DQNQNetwork = field(init=False)
    training_steps: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not isinstance(self.network, DQNQNetwork):
            raise ValueError("network must be a DQNQNetwork")

        if (
            isinstance(self.target_sync_interval, bool)
            or not isinstance(self.target_sync_interval, int)
            or self.target_sync_interval <= 0
        ):
            raise ValueError(
                "target_sync_interval must be a positive integer"
            )

        self.state_encoder = DQNStateEncoder()
        self.target_calculator = DQNTargetCalculator(
            discount_factor=self.discount_factor
        )
        self.loss_calculator = DQNLossCalculator()
        self.optimizer = GradientDescent(
            learning_rate=self.learning_rate
        )

        # Initialize the target network with online network weights.
        self.target_network = DQNQNetwork(
            hidden_size=self.network.hidden_size
        )
        self.sync_target_network()

    def sync_target_network(self) -> None:
        """Synchronize target network with the online network."""
        self.target_network.copy_weights_from(self.network)

    def train_step(self, experience: Experience) -> float:
        """Train the network using one experience."""
        return self.train_batch([experience])



    def train_batch(
        self,
        experiences: list[Experience],
    ) -> float:
        """Train the online network using a batch of experiences."""
        if not isinstance(experiences, list) or not experiences:
            raise ValueError(
                "experiences must be a non-empty list"
            )

        if not all(
            isinstance(experience, Experience)
            for experience in experiences
        ):
            raise ValueError(
                "All items must be Experience instances"
            )

        total_loss = 0.0

        total_gradients = [
            np.zeros_like(self.network.weights_input_hidden),
            np.zeros_like(self.network.bias_hidden),
            np.zeros_like(self.network.weights_hidden_output),
            np.zeros_like(self.network.bias_output),
        ]

        for experience in experiences:
            # Reject actions unavailable in the original state.
            if experience.action not in QLearning.available_actions(
                experience.state
            ):
                raise ValueError(
                    "The recorded action is unavailable in its state."
                )

            inputs = self.state_encoder.encode(experience.state)

            q_values, hidden_values = (
                self.network.forward_with_cache(inputs)
            )

            action_index = self.network.ACTION_ORDER.index(
                experience.action
            )

            if experience.terminated:
                target = self.target_calculator.calculate(
                    experience
                )
            else:
                next_inputs = self.state_encoder.encode(
                    experience.next_state
                )

                # Use the target network for future Q-value estimates.
                next_q_values = self.target_network.forward(
                    next_inputs
                )

                target = self.target_calculator.calculate(
                    experience,
                    next_q_values,
                )

            total_loss += self.loss_calculator.calculate(
                q_values=q_values,
                target=target,
                action_index=action_index,
            )

            gradients = calculate_dqn_gradients(
                q_values=q_values,
                target=target,
                action_index=action_index,
                hidden_values=hidden_values,
                inputs=inputs,
                weights_hidden_output=(
                    self.network.weights_hidden_output
                ),
            )

            for index, gradient in enumerate(gradients):
                total_gradients[index] += gradient

        batch_size = len(experiences)

        average_gradients = [
            gradient / batch_size
            for gradient in total_gradients
        ]

        # Only the online network gets trained.
        self.optimizer.step(
            self.network,
            *average_gradients,
        )

        self.training_steps += 1

        # Periodically synchronize the target network.
        if self.training_steps % self.target_sync_interval == 0:
            self.sync_target_network()

        return total_loss / batch_size



class ReplayBuffer:
    """Store and randomly sample past reinforcement-learning experiences."""

    def __init__(
        self,
        capacity: int,
        seed: int | None = None,
    ) -> None:
        if (
            isinstance(capacity, bool)
            or not isinstance(capacity, int)
            or capacity <= 0
        ):
            raise ValueError("capacity must be a positive integer")

        self.capacity = capacity
        self._experiences: deque[Experience] = deque(maxlen=capacity)
        self._random = random.Random(seed)

    def add(self, experience: Experience) -> None:
        if not isinstance(experience, Experience):
            raise ValueError("experience must be an Experience")

        self._experiences.append(experience)

    def sample(self, batch_size: int) -> list[Experience]:
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

        if batch_size > len(self._experiences):
            raise ValueError(
                "Cannot sample more experiences than the buffer contains"
            )

        return self._random.sample(
            list(self._experiences),
            batch_size,
        )

    def __len__(self) -> int:
        return len(self._experiences)
