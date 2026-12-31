
import pytest

from arena.agents.decision import DecisionType
from arena.agents.perception import AgentPerception
from arena.intelligence.reinforcement_learning import (
    EnergyLevel,
    EpsilonScheduler,
    Experience,
    QLearning,
    QTable,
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


def test_new_q_table_state_starts_with_zero_values():
    q_table = QTable()
    state = make_rl_state()

    values = q_table.get_values(state)

    assert len(values) == 4
    assert set(values) == set(DecisionType)
    assert all(value == 0.0 for value in values.values())


def test_q_table_stores_an_action_value():
    q_table = QTable()
    state = make_rl_state()

    q_table.set_value(
        state,
        DecisionType.SEEK_RESOURCE,
        5.7,
    )

    assert (
        q_table.get_value(state, DecisionType.SEEK_RESOURCE)
        == 5.7
    )


def test_q_table_keeps_different_states_separate():
    q_table = QTable()
    first_state = make_rl_state()

    second_state = RLState(
        energy=EnergyLevel.LOW,
        resource=ResourceProximity.FAR,
        nearby_agent=True,
        boundary_danger=False,
    )

    q_table.set_value(
        first_state,
        DecisionType.SEEK_RESOURCE,
        5.0,
    )

    assert q_table.get_value(
        second_state,
        DecisionType.SEEK_RESOURCE,
    ) == 0.0


def test_q_table_returns_a_copy_of_state_values():
    q_table = QTable()
    state = make_rl_state()

    values = q_table.get_values(state)
    values[DecisionType.SEEK_RESOURCE] = 100.0

    assert q_table.get_value(
        state,
        DecisionType.SEEK_RESOURCE,
    ) == 0.0


def test_q_table_supports_custom_initial_value():
    q_table = QTable(initial_value=1.5)

    values = q_table.get_values(make_rl_state())

    assert all(value == 1.5 for value in values.values())


def test_q_table_rejects_invalid_action():
    with pytest.raises(ValueError):
        QTable().get_value(make_rl_state(), "seek_resource")


def test_q_table_rejects_non_finite_q_value():
    with pytest.raises(ValueError):
        QTable().set_value(
            make_rl_state(),
            DecisionType.IDLE,
            float("nan"),
        )


def test_q_table_rejects_invalid_initial_value():
    with pytest.raises(ValueError):
        QTable(initial_value=float("inf"))

def test_q_table_peek_values_does_not_create_new_state():
    q_table = QTable(initial_value=0.25)
    state = make_rl_state()

    values = q_table.peek_values(state)

    assert len(values) == len(DecisionType)
    assert all(value == 0.25 for value in values.values())
    assert q_table.get_entries() == {}

def test_greedy_selection_chooses_highest_valued_action():
    state = make_rl_state()
    q_table = QTable()

    q_table.set_value(state, DecisionType.SEEK_RESOURCE, 8.0)
    q_table.set_value(state, DecisionType.IDLE, 2.0)

    learner = QLearning(q_table=q_table)

    assert (
        learner.select_greedy_action(state)
        == DecisionType.SEEK_RESOURCE
    )

def test_greedy_selection_ignores_unavailable_actions():
    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.ABSENT,
        nearby_agent=False,
        boundary_danger=False,
    )

    q_table = QTable()
    q_table.set_value(state, DecisionType.SEEK_RESOURCE, 100.0)
    q_table.set_value(state, DecisionType.IDLE, 2.0)

    learner = QLearning(q_table=q_table)

    assert learner.select_greedy_action(state) == DecisionType.IDLE

def test_greedy_selection_does_not_modify_learner_state():
    state = make_rl_state()
    learner = QLearning(seed=42)

    original_entries = learner.q_table.get_entries()
    original_rng_state = learner.rng.getstate()

    for _ in range(10):
        learner.select_greedy_action(state)

    assert learner.q_table.get_entries() == original_entries
    assert learner.rng.getstate() == original_rng_state
    
def test_q_learning_updates_value_using_reward_and_future_value():
    q_table = QTable()

    state = make_rl_state()
    next_state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.FAR,
        nearby_agent=False,
        boundary_danger=False,
    )

    q_table.set_value(state, DecisionType.SEEK_RESOURCE, 3.0)
    q_table.set_value(next_state, DecisionType.SEEK_RESOURCE, 4.0)
    q_table.set_value(next_state, DecisionType.IDLE, 2.0)

    learner = QLearning(
        learning_rate=0.5,
        discount_factor=0.9,
        q_table=q_table,
    )

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=3.0,
        next_state=next_state,
        terminated=False,
    )

    updated_value = learner.update(experience)

    assert updated_value == pytest.approx(4.8)
    assert q_table.get_value(state, DecisionType.SEEK_RESOURCE) == pytest.approx(4.8)


def test_q_learning_terminal_update_ignores_future_value():
    q_table = QTable()
    state = make_rl_state()

    q_table.set_value(state, DecisionType.SEEK_RESOURCE, 2.0)

    learner = QLearning(
        learning_rate=0.5,
        discount_factor=0.9,
        q_table=q_table,
    )

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=-10.0,
        next_state=None,
        terminated=True,
    )

    updated_value = learner.update(experience)

    assert updated_value == pytest.approx(-4.0)


def test_available_actions_only_include_valid_actions():
    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.ABSENT,
        nearby_agent=False,
        boundary_danger=False,
    )

    actions = QLearning.available_actions(state)

    assert actions == (DecisionType.IDLE,)


def test_available_actions_include_all_valid_options():
    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.NEARBY,
        nearby_agent=True,
        boundary_danger=True,
    )

    actions = QLearning.available_actions(state)

    assert set(actions) == set(DecisionType)


def test_q_learning_ignores_unavailable_next_state_actions():
    q_table = QTable()
    state = make_rl_state()

    next_state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.ABSENT,
        nearby_agent=False,
        boundary_danger=False,
    )

    q_table.set_value(next_state, DecisionType.IDLE, 2.0)

    # This value is high, but SEEK_RESOURCE is unavailable in this state.
    q_table.set_value(next_state, DecisionType.SEEK_RESOURCE, 100.0)

    learner = QLearning(
        learning_rate=1.0,
        discount_factor=0.9,
        q_table=q_table,
    )

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=1.0,
        next_state=next_state,
        terminated=False,
    )

    updated_value = learner.update(experience)

    assert updated_value == pytest.approx(2.8)


def test_q_learning_rejects_unavailable_current_action():
    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.ABSENT,
        nearby_agent=False,
        boundary_danger=False,
    )

    experience = Experience(
        state=state,
        action=DecisionType.SEEK_RESOURCE,
        reward=1.0,
        next_state=state,
        terminated=False,
    )

    with pytest.raises(ValueError):
        QLearning().update(experience)


def test_q_learning_rejects_invalid_learning_rate():
    with pytest.raises(ValueError):
        QLearning(learning_rate=0.0)


def test_q_learning_rejects_invalid_discount_factor():
    with pytest.raises(ValueError):
        QLearning(discount_factor=1.5)


def test_q_learning_requires_a_q_table():
    with pytest.raises(ValueError):
        QLearning(q_table="not a QTable")



def test_epsilon_zero_selects_highest_valued_action():
    q_table = QTable()
    state = make_rl_state()

    q_table.set_value(state, DecisionType.SEEK_RESOURCE, 8.0)
    q_table.set_value(state, DecisionType.IDLE, 2.0)

    learner = QLearning(q_table=q_table, seed=42)

    for _ in range(10):
        action = learner.select_action(state, epsilon=0.0)
        assert action == DecisionType.SEEK_RESOURCE


def test_epsilon_one_selects_only_available_actions():
    state = make_rl_state()
    learner = QLearning(seed=42)

    available_actions = learner.available_actions(state)

    for _ in range(20):
        action = learner.select_action(state, epsilon=1.0)
        assert action in available_actions


def test_epsilon_one_respects_action_availability():
    state = RLState(
        energy=EnergyLevel.HIGH,
        resource=ResourceProximity.ABSENT,
        nearby_agent=False,
        boundary_danger=False,
    )

    learner = QLearning(seed=42)

    for _ in range(20):
        assert learner.select_action(
            state,
            epsilon=1.0,
        ) == DecisionType.IDLE


def test_exploration_is_reproducible_with_same_seed():
    state = make_rl_state()

    first_learner = QLearning(seed=123)
    second_learner = QLearning(seed=123)

    first_actions = [
        first_learner.select_action(state, epsilon=1.0)
        for _ in range(20)
    ]

    second_actions = [
        second_learner.select_action(state, epsilon=1.0)
        for _ in range(20)
    ]

    assert first_actions == second_actions


@pytest.mark.parametrize(
    "epsilon",
    [-0.1, 1.1, float("nan"), True],
)
def test_epsilon_rejects_invalid_values(epsilon):
    learner = QLearning(seed=42)

    with pytest.raises(ValueError):
        learner.select_action(
            make_rl_state(),
            epsilon=epsilon,
        )


def test_q_learning_rejects_invalid_seed():
    with pytest.raises(ValueError):
        QLearning(seed=True)


def test_epsilon_scheduler_starts_at_initial_value():
    scheduler = EpsilonScheduler()

    assert scheduler.current_epsilon == 1.0


def test_epsilon_scheduler_reduces_exploration():
    scheduler = EpsilonScheduler(
        initial_epsilon=1.0,
        minimum_epsilon=0.05,
        decay_rate=0.5,
    )

    assert scheduler.decay() == pytest.approx(0.5)
    assert scheduler.decay() == pytest.approx(0.25)
    assert scheduler.decay() == pytest.approx(0.125)


def test_epsilon_scheduler_stops_at_minimum():
    scheduler = EpsilonScheduler(
        initial_epsilon=1.0,
        minimum_epsilon=0.1,
        decay_rate=0.5,
    )

    for _ in range(20):
        scheduler.decay()

    assert scheduler.current_epsilon == pytest.approx(0.1)


def test_epsilon_scheduler_supports_custom_configuration():
    scheduler = EpsilonScheduler(
        initial_epsilon=0.8,
        minimum_epsilon=0.1,
        decay_rate=0.9,
    )

    assert scheduler.current_epsilon == pytest.approx(0.8)
    assert scheduler.decay() == pytest.approx(0.72)


@pytest.mark.parametrize(
    ("initial", "minimum", "decay_rate"),
    [
        (1.5, 0.05, 0.99),
        (0.5, 0.8, 0.99),
        (0.5, -0.1, 0.99),
        (1.0, 0.05, 1.0),
        (1.0, 0.05, 0.0),
        (True, 0.05, 0.99),
    ],
)
def test_epsilon_scheduler_rejects_invalid_configuration(
    initial,
    minimum,
    decay_rate,
):
    with pytest.raises(ValueError):
        EpsilonScheduler(
            initial_epsilon=initial,
            minimum_epsilon=minimum,
            decay_rate=decay_rate,
        )
