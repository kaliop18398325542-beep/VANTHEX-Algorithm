import unittest

from vanthex_algorithm.runtime.assistant import Tool, ToolRegistry
from vanthex_algorithm.runtime.planner import StepStatus, TaskPlanner


class TaskPlannerTests(unittest.TestCase):
    def setUp(self):
        self.tools = ToolRegistry()
        self.calls = []
        self.tools.register(Tool(
            name="record",
            description="Record an operation",
            handler=lambda args: self.calls.append(args["value"]) or {"ok": True},
        ))
        self.planner = TaskPlanner(self.tools, max_steps=5)

    def test_dependency_order(self):
        plan = self.planner.create_plan("ordered work", [
            {
                "step_id": "second",
                "description": "second operation",
                "tool_name": "record",
                "arguments": {"value": 2},
                "depends_on": ["first"],
            },
            {
                "step_id": "first",
                "description": "first operation",
                "tool_name": "record",
                "arguments": {"value": 1},
            },
        ])
        self.planner.execute(plan)
        self.assertEqual(self.calls, [1, 2])
        self.assertEqual(plan.status, "succeeded")

    def test_failed_dependency_blocks_downstream(self):
        def fail(_):
            raise RuntimeError("expected failure")

        tools = ToolRegistry()
        tools.register(Tool("fail", "Always fails", fail))
        planner = TaskPlanner(tools)
        plan = planner.create_plan("failure path", [
            {"step_id": "a", "description": "failure", "tool_name": "fail"},
            {"step_id": "b", "description": "blocked", "depends_on": ["a"]},
        ])
        planner.execute(plan)
        states = {step.step_id: step.status for step in plan.steps}
        self.assertEqual(states["a"], StepStatus.FAILED)
        self.assertEqual(states["b"], StepStatus.BLOCKED)
        self.assertEqual(plan.status, "needs_attention")

    def test_dependency_cycle_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.create_plan("cycle", [
                {"step_id": "a", "description": "a", "depends_on": ["b"]},
                {"step_id": "b", "description": "b", "depends_on": ["a"]},
            ])


if __name__ == "__main__":
    unittest.main()
