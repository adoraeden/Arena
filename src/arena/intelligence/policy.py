
from dataclasses import dataclass

import numpy as np

from arena.agents.decision import AgentDecision, DecisionType
from arena.agents.perception import AgentPerception
from arena.core.vector import Vector2D
from arena.intelligence.network import FeedForwardNetwork


@dataclass
class NeuralNetworkPolicy:
    """Choose agent actions using a feedforward neural network."""

    network: FeedForwardNetwork

    def __post_init__(self) -> None:
        """Validate the network architecture."""
        if self.network.input_size != 11:
            raise ValueError("The policy requires 11 network inputs.")

        if self.network.output_size != 4:
            raise ValueError("The policy requires 4 network outputs.")

    def decide(self, perception: AgentPerception) -> AgentDecision:
        """Choose the highest-scoring action that is currently available."""
        inputs = np.asarray(perception.to_vector(), dtype=float)
        outputs = self.network.forward(inputs)

        available_actions = self._available_actions(perception)
        masked_outputs = outputs.copy()

        for index, action in enumerate(DecisionType):
            if action not in available_actions:
                masked_outputs[index] = -np.inf

        selected_action = int(np.argmax(masked_outputs))
        action = list(DecisionType)[selected_action]

        direction = self._get_direction(action, perception)

        return AgentDecision(
            action=action,
            direction=direction,
        )

    @staticmethod
    def _available_actions(
        perception: AgentPerception,
    ) -> list[DecisionType]:
        """Return actions with valid movement directions."""
        available_actions = [DecisionType.IDLE]

        resource_direction = Vector2D(
            perception.resource_direction_x,
            perception.resource_direction_y,
        )

        if resource_direction.magnitude() > 0:
            available_actions.append(DecisionType.SEEK_RESOURCE)

        agent_direction = Vector2D(
            perception.agent_direction_x,
            perception.agent_direction_y,
        )

        if (
            perception.agent_distance <= 0.1
            and agent_direction.magnitude() > 0
        ):
            available_actions.append(DecisionType.AVOID_AGENT)

        boundary_x = 0.0
        boundary_y = 0.0

        if perception.left_boundary_distance <= 0.1:
            boundary_x += 1.0

        if perception.right_boundary_distance <= 0.1:
            boundary_x -= 1.0

        if perception.top_boundary_distance <= 0.1:
            boundary_y += 1.0

        if perception.bottom_boundary_distance <= 0.1:
            boundary_y -= 1.0

        if boundary_x != 0 or boundary_y != 0:
            available_actions.append(DecisionType.AVOID_BOUNDARY)

        return available_actions

    @staticmethod
    def _get_direction(
        action: DecisionType,
        perception: AgentPerception,
    ) -> Vector2D:
        """Determine movement direction for the selected action."""
        if action == DecisionType.SEEK_RESOURCE:
            return Vector2D(
                perception.resource_direction_x,
                perception.resource_direction_y,
            )

        if action == DecisionType.AVOID_AGENT:
            return Vector2D(
                -perception.agent_direction_x,
                -perception.agent_direction_y,
            )

        if action == DecisionType.AVOID_BOUNDARY:
            x_direction = 0.0
            y_direction = 0.0

            if perception.left_boundary_distance <= 0.1:
                x_direction += 1.0

            if perception.right_boundary_distance <= 0.1:
                x_direction -= 1.0

            if perception.top_boundary_distance <= 0.1:
                y_direction += 1.0

            if perception.bottom_boundary_distance <= 0.1:
                y_direction -= 1.0

            return Vector2D(x_direction, y_direction).normalized()

        return Vector2D(0.0, 0.0)
