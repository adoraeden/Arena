
import numpy as np
import pytest

from arena.agents.agent import Agent
from arena.agents.decision import DecisionType, RuleBasedPolicy
from arena.agents.perception import AgentPerception, PerceptionSystem
from arena.core.vector import Vector2D
from arena.experiments.imitation_dataset import (
    DemonstrationRecorder,
    build_imitation_dataset,
    collect_episode_demonstrations,
    collect_multiple_episode_demonstrations,
    count_action_examples,
    create_controlled_imitation_episode_scenarios,
    create_idle_imitation_episode_scenarios,
    create_imitation_episode_scenarios,
    encode_action,
    encode_actions,
    generate_imitation_dataset,
)
from arena.resources.resource import Resource
from arena.simulation.world import WorldBounds


def create_perception(**overrides: float) -> AgentPerception:
    values = {
        "energy_ratio": 0.5,
        "resource_distance": 0.2,
        "resource_direction_x": 1.0,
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


def test_recorder_returns_teacher_decision() -> None:
    perception = create_perception()
    teacher = RuleBasedPolicy()
    recorder = DemonstrationRecorder(teacher=teacher)

    expected = teacher.decide(perception)
    actual = recorder.decide(perception)

    assert actual == expected


def test_recorder_stores_observation_and_action() -> None:
    perception = create_perception(energy_ratio=0.75)
    recorder = DemonstrationRecorder()

    decision = recorder.decide(perception)

    assert recorder.observations == [perception.to_vector()]
    assert recorder.actions == [decision.action]


def test_recorder_preserves_multiple_demonstrations_in_order() -> None:
    recorder = DemonstrationRecorder()

    resource_perception = create_perception()

    boundary_perception = create_perception(
        left_boundary_distance=0.05,
    )

    idle_perception = create_perception(
        resource_direction_x=0.0,
        resource_direction_y=0.0,
    )

    recorder.decide(resource_perception)
    recorder.decide(boundary_perception)
    recorder.decide(idle_perception)

    assert recorder.actions == [
        DecisionType.SEEK_RESOURCE,
        DecisionType.AVOID_BOUNDARY,
        DecisionType.IDLE,
    ]

    assert recorder.observations == [
        resource_perception.to_vector(),
        boundary_perception.to_vector(),
        idle_perception.to_vector(),
    ]


def test_recorder_does_not_change_the_teacher_policy() -> None:
    perception = create_perception()
    teacher = RuleBasedPolicy()
    recorder = DemonstrationRecorder(teacher=teacher)

    expected = teacher.decide(perception)
    recorded = recorder.decide(perception)

    assert recorded == expected
    assert len(recorder.observations) == 1
    assert len(recorder.actions) == 1


def test_episode_collection_records_simulation_decision() -> None:
    agent = Agent(
        position=Vector2D(500, 350),
        velocity=Vector2D(0, 0),
    )
    resource = Resource(position=Vector2D(600, 350))

    recorder = collect_episode_demonstrations(
        agents=[agent],
        resources=[resource],
        episode_duration=1.0 / 60.0,
    )

    assert len(recorder.observations) == 1
    assert len(recorder.observations[0]) == 11
    assert recorder.actions == [DecisionType.SEEK_RESOURCE]
    assert agent.position.x > 500


def test_episode_collection_records_multiple_agents() -> None:
    agents = [
        Agent(
            position=Vector2D(400, 350),
            velocity=Vector2D(0, 0),
        ),
        Agent(
            position=Vector2D(700, 350),
            velocity=Vector2D(0, 0),
        ),
    ]

    resource = Resource(position=Vector2D(550, 350))

    recorder = collect_episode_demonstrations(
        agents=agents,
        resources=[resource],
        episode_duration=1.0 / 60.0,
    )

    assert len(recorder.observations) == 2
    assert len(recorder.actions) == 2


def test_episode_collection_rejects_empty_population() -> None:
    with pytest.raises(ValueError, match="At least one agent"):
        collect_episode_demonstrations(
            agents=[],
            resources=[],
        )


def test_episode_collection_rejects_non_positive_duration() -> None:
    with pytest.raises(ValueError, match="Episode duration"):
        collect_episode_demonstrations(
            agents=[
                Agent(
                    position=Vector2D(500, 350),
                    velocity=Vector2D(0, 0),
                )
            ],
            resources=[],
            episode_duration=0,
        )


def create_episode(start_x: float):
    agent = Agent(
        position=Vector2D(start_x, 350),
        velocity=Vector2D(0, 0),
    )
    resource = Resource(
        position=Vector2D(start_x + 100, 350),
    )
    return [agent], [resource]


def test_multiple_episode_collection_returns_separate_recorders() -> None:
    episodes = [
        create_episode(300),
        create_episode(600),
    ]

    recorders = collect_multiple_episode_demonstrations(
        episodes=episodes,
        episode_duration=1.0 / 60.0,
    )

    assert len(recorders) == 2
    assert len(recorders[0].observations) == 1
    assert len(recorders[1].observations) == 1
    assert recorders[0] is not recorders[1]


def test_multiple_episodes_use_different_starting_observations() -> None:
    episodes = [
        create_episode(300),
        create_episode(700),
    ]

    recorders = collect_multiple_episode_demonstrations(
        episodes=episodes,
        episode_duration=1.0 / 60.0,
    )

    assert (
        recorders[0].observations[0]
        != recorders[1].observations[0]
    )


def test_multiple_episode_collection_rejects_empty_episodes() -> None:
    with pytest.raises(ValueError, match="At least one episode"):
        collect_multiple_episode_demonstrations(episodes=[])


def test_multiple_episodes_reject_reused_agents() -> None:
    episode = create_episode(300)

    with pytest.raises(ValueError, match="fresh agent"):
        collect_multiple_episode_demonstrations(
            episodes=[episode, episode],
            episode_duration=1.0 / 60.0,
        )


def test_multiple_episodes_reject_reused_resources() -> None:
    first_episode = create_episode(300)
    second_agent = Agent(
        position=Vector2D(700, 350),
        velocity=Vector2D(0, 0),
    )

    second_episode = [
        [second_agent],
        first_episode[1],
    ]

    with pytest.raises(ValueError, match="fresh resource"):
        collect_multiple_episode_demonstrations(
            episodes=[first_episode, second_episode],
            episode_duration=1.0 / 60.0,
        )


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (DecisionType.SEEK_RESOURCE, [1, -1, -1, -1]),
        (DecisionType.AVOID_AGENT, [-1, 1, -1, -1]),
        (DecisionType.AVOID_BOUNDARY, [-1, -1, 1, -1]),
        (DecisionType.IDLE, [-1, -1, -1, 1]),
    ],
)
def test_encode_action_returns_expected_target(
    action: DecisionType,
    expected: list[int],
) -> None:
    assert np.array_equal(
        encode_action(action),
        np.array(expected, dtype=float),
    )


def test_encode_actions_preserves_action_order() -> None:
    actions = [
        DecisionType.SEEK_RESOURCE,
        DecisionType.AVOID_AGENT,
        DecisionType.IDLE,
    ]

    targets = encode_actions(actions)

    assert targets.shape == (3, 4)
    assert np.array_equal(targets[0], [1, -1, -1, -1])
    assert np.array_equal(targets[1], [-1, 1, -1, -1])
    assert np.array_equal(targets[2], [-1, -1, -1, 1])


def test_encode_actions_handles_empty_sequence() -> None:
    targets = encode_actions([])

    assert targets.shape == (0, 4)


def test_encode_action_rejects_invalid_action() -> None:
    with pytest.raises(ValueError, match="DecisionType"):
        encode_action("unknown")  # type: ignore[arg-type]


def test_build_imitation_dataset_creates_correct_shapes() -> None:
    training = DemonstrationRecorder()
    training.decide(create_perception())
    training.decide(
        create_perception(left_boundary_distance=0.05)
    )

    evaluation = DemonstrationRecorder()
    evaluation.decide(create_perception(resource_distance=0.4))

    dataset = build_imitation_dataset(
        training_recorders=[training],
        evaluation_recorders=[evaluation],
    )

    assert dataset.training_inputs.shape == (2, 11)
    assert dataset.training_targets.shape == (2, 4)
    assert dataset.evaluation_inputs.shape == (1, 11)
    assert dataset.evaluation_targets.shape == (1, 4)


def test_build_imitation_dataset_preserves_input_target_pairs() -> None:
    recorder = DemonstrationRecorder()

    perception = create_perception()
    decision = recorder.decide(perception)

    evaluation_recorder = DemonstrationRecorder()
    evaluation_recorder.decide(create_perception())

    dataset = build_imitation_dataset(
        training_recorders=[recorder],
        evaluation_recorders=[evaluation_recorder],
    )

    assert np.array_equal(
        dataset.training_inputs[0],
        np.array(perception.to_vector()),
    )

    assert np.array_equal(
        dataset.training_targets[0],
        encode_action(decision.action),
    )


def test_build_imitation_dataset_rejects_empty_training_episodes() -> None:
    evaluation = DemonstrationRecorder()
    evaluation.decide(create_perception())

    with pytest.raises(ValueError, match="Training episodes"):
        build_imitation_dataset(
            training_recorders=[],
            evaluation_recorders=[evaluation],
        )


def test_build_imitation_dataset_rejects_empty_evaluation_episodes() -> None:
    training = DemonstrationRecorder()
    training.decide(create_perception())

    with pytest.raises(ValueError, match="Evaluation episodes"):
        build_imitation_dataset(
            training_recorders=[training],
            evaluation_recorders=[],
        )


def test_build_imitation_dataset_rejects_shared_episode_recorder() -> None:
    recorder = DemonstrationRecorder()
    recorder.decide(create_perception())

    with pytest.raises(ValueError, match="unique"):
        build_imitation_dataset(
            training_recorders=[recorder],
            evaluation_recorders=[recorder],
        )


def test_scenario_generator_creates_requested_episodes() -> None:
    episodes = create_imitation_episode_scenarios(
        episode_count=3,
        agents_per_episode=4,
        resources_per_episode=2,
        seed=42,
    )

    assert len(episodes) == 3

    for agents, resources in episodes:
        assert len(agents) == 4
        assert len(resources) == 2


def test_scenario_generator_creates_independent_agents_and_resources() -> None:
    episodes = create_imitation_episode_scenarios(
        episode_count=3,
        agents_per_episode=4,
        resources_per_episode=2,
        seed=42,
    )

    all_agents = [
        agent
        for agents, _ in episodes
        for agent in agents
    ]

    all_resources = [
        resource
        for _, resources in episodes
        for resource in resources
    ]

    assert len({id(agent) for agent in all_agents}) == len(all_agents)
    assert len({id(resource) for resource in all_resources}) == len(
        all_resources
    )


def test_scenario_generator_is_reproducible() -> None:
    first = create_imitation_episode_scenarios(seed=42)
    second = create_imitation_episode_scenarios(seed=42)

    for (first_agents, first_resources), (
        second_agents,
        second_resources,
    ) in zip(first, second, strict=True):
        assert [agent.position for agent in first_agents] == [
            agent.position for agent in second_agents
        ]

        assert [resource.position for resource in first_resources] == [
            resource.position for resource in second_resources
        ]


def test_scenario_generator_changes_with_different_seeds() -> None:
    first = create_imitation_episode_scenarios(seed=42)
    second = create_imitation_episode_scenarios(seed=123)

    assert first[0][0][0].position != second[0][0][0].position


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"episode_count": 0}, "Episode count"),
        ({"agents_per_episode": 0}, "Agents per episode"),
        ({"resources_per_episode": -1}, "Resources per episode"),
        ({"episode_count": True}, "Episode count"),
    ],
)
def test_scenario_generator_rejects_invalid_configuration(
    arguments: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        create_imitation_episode_scenarios(**arguments)


def test_generate_imitation_dataset_creates_requested_shapes() -> None:
    dataset = generate_imitation_dataset(
        training_episode_count=2,
        evaluation_episode_count=1,
        agents_per_episode=2,
        resources_per_episode=1,
        episode_duration=1.0 / 60.0,
        seed=42,
        idle_training_episode_count=0,
        idle_evaluation_episode_count=0,
        controlled_training_variations=0,
        controlled_evaluation_variations=0,
    )

    assert dataset.training_inputs.shape == (4, 11)
    assert dataset.training_targets.shape == (4, 4)
    assert dataset.evaluation_inputs.shape == (2, 11)
    assert dataset.evaluation_targets.shape == (2, 4)


def test_generated_dataset_contains_valid_action_targets() -> None:
    dataset = generate_imitation_dataset(
        training_episode_count=2,
        evaluation_episode_count=1,
        agents_per_episode=2,
        episode_duration=1.0 / 60.0,
        seed=42,
    )

    for targets in (
        dataset.training_targets,
        dataset.evaluation_targets,
    ):
        assert np.all(np.isin(targets, (-1.0, 1.0)))
        assert np.all(np.sum(targets == 1.0, axis=1) == 1)


def test_generated_dataset_is_reproducible() -> None:
    first = generate_imitation_dataset(
        training_episode_count=2,
        evaluation_episode_count=1,
        agents_per_episode=2,
        episode_duration=1.0 / 60.0,
        seed=42,
    )

    second = generate_imitation_dataset(
        training_episode_count=2,
        evaluation_episode_count=1,
        agents_per_episode=2,
        episode_duration=1.0 / 60.0,
        seed=42,
    )

    assert np.array_equal(first.training_inputs, second.training_inputs)
    assert np.array_equal(first.training_targets, second.training_targets)
    assert np.array_equal(first.evaluation_inputs, second.evaluation_inputs)
    assert np.array_equal(first.evaluation_targets, second.evaluation_targets)


def test_generated_training_and_evaluation_inputs_are_separate() -> None:
    dataset = generate_imitation_dataset(
        training_episode_count=2,
        evaluation_episode_count=1,
        agents_per_episode=2,
        episode_duration=1.0 / 60.0,
        seed=42,
    )

    assert not np.shares_memory(
        dataset.training_inputs,
        dataset.evaluation_inputs,
    )

    assert not np.array_equal(
        dataset.training_inputs,
        dataset.evaluation_inputs,
    )


def test_resource_free_episode_records_idle_decisions_without_spawning() -> None:
    agent = Agent(
        position=Vector2D(500, 350),
        velocity=Vector2D(0, 0),
    )

    recorder = collect_episode_demonstrations(
        agents=[agent],
        resources=[],
        episode_duration=5.1,
        enable_resource_spawning=False,
    )

    assert len(recorder.actions) > 1
    assert all(
        action == DecisionType.IDLE
        for action in recorder.actions
    )


def test_idle_scenarios_have_one_agent_and_no_resources() -> None:
    episodes = create_idle_imitation_episode_scenarios(
        episode_count=3,
        seed=42,
    )

    assert len(episodes) == 3

    for agents, resources in episodes:
        assert len(agents) == 1
        assert resources == []
        assert agents[0].alive


def test_idle_scenarios_use_fresh_agents() -> None:
    episodes = create_idle_imitation_episode_scenarios(
        episode_count=3,
        seed=42,
    )

    agents = [episode_agents[0] for episode_agents, _ in episodes]

    assert len({id(agent) for agent in agents}) == 3


def test_idle_scenarios_are_reproducible() -> None:
    first = create_idle_imitation_episode_scenarios(seed=42)
    second = create_idle_imitation_episode_scenarios(seed=42)

    first_positions = [
        agents[0].position for agents, _ in first
    ]
    second_positions = [
        agents[0].position for agents, _ in second
    ]

    assert first_positions == second_positions


def test_generated_dataset_includes_idle_examples_in_both_splits() -> None:
    dataset = generate_imitation_dataset(
        training_episode_count=2,
        evaluation_episode_count=1,
        agents_per_episode=2,
        resources_per_episode=1,
        episode_duration=1.0 / 60.0,
        seed=42,
        idle_training_episode_count=1,
        idle_evaluation_episode_count=1,
        controlled_training_variations=0,
        controlled_evaluation_variations=0,
    )

    training_counts = count_action_examples(dataset.training_targets)
    evaluation_counts = count_action_examples(dataset.evaluation_targets)

    assert training_counts[DecisionType.IDLE] == 1
    assert evaluation_counts[DecisionType.IDLE] == 1

    assert dataset.training_inputs.shape == (5, 11)
    assert dataset.evaluation_inputs.shape == (3, 11)


def test_idle_episode_count_rejects_negative_values() -> None:
    with pytest.raises(ValueError, match="Idle training episode count"):
        generate_imitation_dataset(idle_training_episode_count=-1)


def test_idle_episode_count_rejects_boolean_values() -> None:
    with pytest.raises(ValueError, match="Idle evaluation episode count"):
        generate_imitation_dataset(idle_evaluation_episode_count=True)


def test_controlled_scenarios_produce_expected_teacher_actions():
    scenarios = create_controlled_imitation_episode_scenarios(
        variations_per_scenario=2,
        seed=42,
    )

    expected_actions = (
        DecisionType.SEEK_RESOURCE,
        DecisionType.IDLE,
        DecisionType.AVOID_AGENT,
        DecisionType.AVOID_AGENT,
        DecisionType.AVOID_BOUNDARY,
        DecisionType.AVOID_BOUNDARY,
        DecisionType.SEEK_RESOURCE,
        DecisionType.SEEK_RESOURCE,
    )

    perception_system = PerceptionSystem()
    teacher = RuleBasedPolicy()
    world = WorldBounds()

    assert len(scenarios) == 16

    for index, (agents, resources) in enumerate(scenarios):
        perceptions = [
            perception_system.observe(agent, agents, resources, world)
            for agent in agents
        ]

        decisions = [
            teacher.decide(perception)
            for perception in perceptions
        ]

        expected = expected_actions[index % len(expected_actions)]

        assert decisions[0].action == expected

        # In the combined-threat scenario, the second agent
        # should avoid the nearby agent without triggering boundary avoidance.
        if index % len(expected_actions) == 5:
            assert decisions[1].action == DecisionType.AVOID_AGENT


def test_generated_dataset_includes_controlled_scenarios():
    dataset = generate_imitation_dataset(
        training_episode_count=1,
        evaluation_episode_count=1,
        idle_training_episode_count=0,
        idle_evaluation_episode_count=0,
        controlled_training_variations=1,
        controlled_evaluation_variations=1,
        episode_duration=1.0 / 60.0,
        seed=42,
    )

    # Five normal agents plus twelve controlled-scenario agents.
    assert dataset.training_inputs.shape == (17, 11)
    assert dataset.evaluation_inputs.shape == (17, 11)

    assert dataset.training_targets.shape == (17, 4)
    assert dataset.evaluation_targets.shape == (17, 4)
