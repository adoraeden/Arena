
import pytest

from arena.agents.decision import DecisionType
from arena.agents.perception import AgentPerception
from arena.intelligence.reinforcement_learning import (
    EnergyLevel,
    Experience,
    ResourceProximity,
    RewardCalculator,
    RLState,
    StateEncoder,
)


def make_perception(**overrides):
    values = {
        "energy_ratio": 0.5,
        "resource_distance": 1.0,
        "resource_direction_x": 0.0,
        "resource_direction_y": 0.0,
        "agent_distance": 1.0,
        "agent_direction_x": 0.0,
        "agent_direction_y": 0.0,
        "left_boundary_distance": 0.5,
        "right_boundary_distance": 0.5,
        "top_boundary_distance": 0.5,
        "bottom_boundary_distance": 0.5,
    }

    values.update(overrides)
    return AgentPerception(**values)


def test_encode_low_energy():
    state = StateEncoder().encode(
        make_perception(energy_ratio=0.2)
    )

    assert state.energy == EnergyLevel.LOW


def test_encode_medium_energy():
    state = StateEncoder().encode(
        make_perception(energy_ratio=0.5)
    )

    assert state.energy == EnergyLevel.MEDIUM


def test_encode_high_energy():
    state = StateEncoder().encode(
        make_perception(energy_ratio=0.9)
    )

    assert state.energy == EnergyLevel.HIGH


def test_encode_absent_resource():
    state = StateEncoder().encode(make_perception())

    assert state.resource == ResourceProximity.ABSENT


def test_encode_nearby_resource():
    state = StateEncoder().encode(
        make_perception(
            resource_distance=0.2,
            resource_direction_x=1.0,
        )
    )

    assert state.resource == ResourceProximity.NEARBY


def test_encode_far_resource():
    state = StateEncoder().encode(
        make_perception(
            resource_distance=0.5,
            resource_direction_x=1.0,
        )
    )

    assert state.resource == ResourceProximity.FAR


def test_detect_nearby_agent():
    state = StateEncoder().encode(
        make_perception(
            agent_distance=0.05,
            agent_direction_x=1.0,
        )
    )

    assert state.nearby_agent is True


def test_detect_boundary_danger():
    state = StateEncoder().encode(
        make_perception(left_boundary_distance=0.05)
    )

    assert state.boundary_danger is True


def test_state_can_be_used_as_dictionary_key():
    encoder = StateEncoder()
    state = encoder.encode(make_perception())

    q_table = {state: [0.0, 0.0, 0.0, 0.0]}

    assert q_table[state] == [0.0, 0.0, 0.0, 0.0]


def test_invalid_energy_thresholds():
    with pytest.raises(ValueError):
        StateEncoder(
            low_energy_threshold=0.8,
            high_energy_threshold=0.2,
        )


def test_invalid_energy_ratio():
    with pytest.raises(ValueError):
        StateEncoder().encode(
            make_perception(energy_ratio=1.5)
        )


def test_reward_combines_resource_and_survival_gains():
    calculator = RewardCalculator()

    reward = calculator.calculate(
        previous_resources=2.0,
        current_resources=5.0,
        previous_survival_time=10.0,
        current_survival_time=12.0,
        was_alive=True,
        is_alive=True,
    )

    assert reward == pytest.approx(5.0)


def test_survival_without_resource_collection_is_rewarded():
    calculator = RewardCalculator()

    reward = calculator.calculate(
        previous_resources=5.0,
        current_resources=5.0,
        previous_survival_time=10.0,
        current_survival_time=11.0,
        was_alive=True,
        is_alive=True,
    )

    assert reward == pytest.approx(1.0)


def test_death_penalty_is_applied():
    calculator = RewardCalculator()

    reward = calculator.calculate(
        previous_resources=2.0,
        current_resources=5.0,
        previous_survival_time=10.0,
        current_survival_time=12.0,
        was_alive=True,
        is_alive=False,
    )

    assert reward == pytest.approx(-5.0)


def test_dead_agent_does_not_receive_repeated_death_penalty():
    calculator = RewardCalculator()

    reward = calculator.calculate(
        previous_resources=5.0,
        current_resources=5.0,
        previous_survival_time=10.0,
        current_survival_time=10.0,
        was_alive=False,
        is_alive=False,
    )

    assert reward == 0.0


def test_alive_agent_at_episode_end_has_no_death_penalty():
    calculator = RewardCalculator()

    reward = calculator.calculate(
        previous_resources=5.0,
        current_resources=5.0,
        previous_survival_time=9.0,
        current_survival_time=10.0,
        was_alive=True,
        is_alive=True,
    )

    assert reward == pytest.approx(1.0)


def test_cannot_restore_a_dead_agent_to_alive():
    calculator = RewardCalculator()

    with pytest.raises(ValueError):
        calculator.calculate(
            previous_resources=5.0,
            current_resources=5.0,
            previous_survival_time=10.0,
            current_survival_time=10.0,
            was_alive=False,
            is_alive=True,
        )


def test_resource_measurement_cannot_decrease():
    calculator = RewardCalculator()

    with pytest.raises(ValueError):
        calculator.calculate(
            previous_resources=5.0,
            current_resources=3.0,
            previous_survival_time=10.0,
            current_survival_time=11.0,
            was_alive=True,
            is_alive=True,
        )


def test_negative_death_penalty_is_rejected():
    with pytest.raises(ValueError):
        RewardCalculator(death_penalty=-10.0)


def make_rl_state():
    return RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.NEARBY,
        nearby_agent=False,
        boundary_danger=False,
    )


def test_create_valid_experience():
    state = make_rl_state()
    next_state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.FAR,
        nearby_agent=False,
        boundary_danger=False,
    )

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=4.0,
        next_state=next_state,
        terminated=False,
    )

    assert experience.state == state
    assert experience.action == DecisionType.SEEK_RESOURCE
    assert experience.reward == 4.0
    assert experience.next_state == next_state
    assert experience.terminated is False


def test_create_terminal_experience():
    experience = Experience(
        state=make_rl_state(),
        action=DecisionType.SEEK_RESOURCE,
        reward=-10.0,
        next_state=None,
        terminated=True,
    )

    assert experience.next_state is None
    assert experience.terminated is True


def test_reject_invalid_state():
    with pytest.raises(ValueError):
        Experience(
            state="high energy",
            action=DecisionType.IDLE,
            reward=1.0,
            next_state=make_rl_state(),
            terminated=False,
        )


def test_reject_invalid_action():
    with pytest.raises(ValueError):
        Experience(
            state=make_rl_state(),
            action="seek resource",
            reward=1.0,
            next_state=make_rl_state(),
            terminated=False,
        )


def test_reject_non_finite_reward():
    with pytest.raises(ValueError):
        Experience(
            state=make_rl_state(),
            action=DecisionType.IDLE,
            reward=float("nan"),
            next_state=make_rl_state(),
            terminated=False,
        )


def test_reject_terminal_experience_with_next_state():
    with pytest.raises(ValueError):
        Experience(
            state=make_rl_state(),
            action=DecisionType.IDLE,
            reward=-10.0,
            next_state=make_rl_state(),
            terminated=True,
        )


def test_reject_non_terminal_experience_without_next_state():
    with pytest.raises(ValueError):
        Experience(
            state=make_rl_state(),
            action=DecisionType.IDLE,
            reward=1.0,
            next_state=None,
            terminated=False,
        )


