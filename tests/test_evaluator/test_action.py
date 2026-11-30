import pytest

from tau2.data_model.message import AssistantMessage, Tick, ToolCall, UserMessage
from tau2.data_model.tasks import Action, RewardType, Task
from tau2.environment.toolkit import ToolType
from tau2.evaluator.evaluator_action import ActionEvaluator, FullDuplexActionEvaluator


@pytest.mark.parametrize(
    "full_duplex", [False, True], ids=["half-duplex", "full-duplex"]
)
@pytest.mark.parametrize(
    ("observed_items", "first_compare_args", "expected_matches"),
    [
        (["a"], ["item"], [True, False]),
        (["a", "a"], ["item"], [True, True]),
        (["a", "b"], ["item"], [True, False]),
        (["a", "b"], [], [True, True]),
    ],
    ids=["one-call", "two-calls", "argument-mismatch", "overlapping-filters"],
)
def test_action_expectations_use_distinct_matching_calls(
    full_duplex, observed_items, first_compare_args, expected_matches
):
    actions = [
        Action(
            action_id="first",
            name="record_item",
            arguments={"item": "a"},
            compare_args=first_compare_args,
        ),
        Action(
            action_id="second",
            name="record_item",
            arguments={"item": "a"},
            compare_args=["item"],
        ),
    ]
    task = Task(
        id="repeated-actions",
        user_scenario={"instructions": "Record the requested items."},
        evaluation_criteria={"actions": actions, "reward_basis": [RewardType.ACTION]},
    )
    calls = [
        ToolCall(name="record_item", arguments={"item": item, "source": "fixture"})
        for item in observed_items
    ]
    tool_types = {"record_item": ToolType.WRITE}
    if full_duplex:
        trajectory = [Tick(tick_id=0, timestamp="0", agent_tool_calls=calls)]
        result = FullDuplexActionEvaluator.calculate_reward(
            task, trajectory, tool_types
        )
    else:
        trajectory = [AssistantMessage(role="assistant", tool_calls=calls)]
        result = ActionEvaluator.calculate_reward(task, trajectory, tool_types)

    assert [check.action.action_id for check in result.action_checks] == [
        "first",
        "second",
    ]
    assert [check.tool_type for check in result.action_checks] == [ToolType.WRITE] * 2
    assert [check.action_match for check in result.action_checks] == expected_matches
    assert [check.action_reward for check in result.action_checks] == [
        float(match) for match in expected_matches
    ]
    assert result.reward == float(all(expected_matches))
    assert result.reward_breakdown == {RewardType.ACTION: result.reward}


@pytest.mark.parametrize(
    "full_duplex", [False, True], ids=["half-duplex", "full-duplex"]
)
@pytest.mark.parametrize(("call_count", "expected_reward"), [(1, 0.0), (8, 1.0)])
def test_eight_user_expectations_require_eight_call_occurrences(
    full_duplex, call_count, expected_reward
):
    actions = [
        Action(
            action_id=f"request-{index}",
            name="request_help",
            arguments={},
            compare_args=[],
            requestor="user",
        )
        for index in range(8)
    ]
    actions.append(
        Action(action_id="acknowledge", name="acknowledge_help", arguments={})
    )
    task = Task(
        id="repeated-user-actions",
        user_scenario={"instructions": "Request help."},
        evaluation_criteria={"actions": actions, "reward_basis": [RewardType.ACTION]},
    )
    user_calls = [
        ToolCall(
            id=f"user-{index}",
            name="request_help",
            arguments={},
            requestor="user",
        )
        for index in range(call_count)
    ]
    assistant_call = ToolCall(id="assistant", name="acknowledge_help", arguments={})
    if full_duplex:
        tick = Tick(
            tick_id=0,
            timestamp="0",
            user_tool_calls=user_calls,
            agent_tool_calls=[assistant_call],
        )
        result = FullDuplexActionEvaluator.calculate_reward(task, [tick])
    else:
        result = ActionEvaluator.calculate_reward(
            task,
            [
                UserMessage(role="user", tool_calls=user_calls),
                AssistantMessage(role="assistant", tool_calls=[assistant_call]),
            ],
        )

    assert sum(check.action_match for check in result.action_checks[:8]) == call_count
    assert result.action_checks[8].action_match
    assert result.reward_breakdown == {RewardType.ACTION: expected_reward}
    assert result.reward == expected_reward
