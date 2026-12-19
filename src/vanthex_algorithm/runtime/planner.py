"""Bounded task planning and execution feedback for VANTHEX.

Plans are data, not executable code. Only registered tool handlers can perform
side effects. Every step has an explicit state and bounded retry count.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping

from .assistant import ToolRegistry


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass
class PlanStep:
    step_id: str
    description: str
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    max_attempts: int = 1
    result: Any = None
    error: str | None = None


@dataclass
class TaskPlan:
    plan_id: str
    goal: str
    steps: list[PlanStep]
    created_at: float = field(default_factory=time.time)
    status: str = "pending"


class PlanValidationError(ValueError):
    pass


class TaskPlanner:
    def __init__(self, tools: ToolRegistry, *, max_steps: int = 12):
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.tools = tools
        self.max_steps = max_steps

    def create_plan(self, goal: str, step_specs: list[Mapping[str, Any]]) -> TaskPlan:
        if not goal.strip():
            raise PlanValidationError("goal must not be empty")
        if not step_specs or len(step_specs) > self.max_steps:
            raise PlanValidationError(f"plan must contain 1..{self.max_steps} steps")
        steps: list[PlanStep] = []
        ids: set[str] = set()
        for spec in step_specs:
            step_id = str(spec.get("step_id") or uuid.uuid4().hex[:10])
            if step_id in ids:
                raise PlanValidationError(f"duplicate step id: {step_id}")
            ids.add(step_id)
            tool_name = spec.get("tool_name")
            if tool_name is not None and not isinstance(tool_name, str):
                raise PlanValidationError("tool_name must be a string")
            args = spec.get("arguments", {})
            if not isinstance(args, dict):
                raise PlanValidationError("step arguments must be an object")
            deps = tuple(spec.get("depends_on", ()))
            if any(not isinstance(dep, str) for dep in deps):
                raise PlanValidationError("dependencies must be step ids")
            attempts = int(spec.get("max_attempts", 1))
            if attempts < 1 or attempts > 3:
                raise PlanValidationError("max_attempts must be between 1 and 3")
            steps.append(PlanStep(
                step_id=step_id,
                description=str(spec.get("description", "")).strip(),
                tool_name=tool_name,
                arguments=args,
                depends_on=deps,
                max_attempts=attempts,
            ))
        known = {step.step_id for step in steps}
        for step in steps:
            missing = set(step.depends_on) - known
            if missing:
                raise PlanValidationError(f"unknown dependencies for {step.step_id}: {sorted(missing)}")
            if step.step_id in step.depends_on:
                raise PlanValidationError("a step cannot depend on itself")
        self._topological_order(steps)
        return TaskPlan(plan_id=uuid.uuid4().hex, goal=goal.strip(), steps=steps)

    @staticmethod
    def _topological_order(steps: list[PlanStep]) -> list[PlanStep]:
        by_id = {step.step_id: step for step in steps}
        pending = set(by_id)
        ordered: list[PlanStep] = []
        while pending:
            ready = [
                by_id[key] for key in pending
                if set(by_id[key].depends_on).issubset({s.step_id for s in ordered})
            ]
            if not ready:
                raise PlanValidationError("dependency cycle detected")
            ready.sort(key=lambda item: item.step_id)
            ordered.extend(ready)
            pending.difference_update(step.step_id for step in ready)
        return ordered

    def execute(self, plan: TaskPlan, *, stop_on_error: bool = True) -> TaskPlan:
        plan.status = "running"
        ordered = self._topological_order(plan.steps)
        by_id = {step.step_id: step for step in plan.steps}
        for step in ordered:
            dependencies = [by_id[key] for key in step.depends_on]
            if any(dep.status != StepStatus.SUCCEEDED for dep in dependencies):
                step.status = StepStatus.BLOCKED
                step.error = "one or more dependencies did not succeed"
                continue
            if step.tool_name is None:
                step.status = StepStatus.SUCCEEDED
                step.result = {"acknowledged": True, "description": step.description}
                continue
            step.status = StepStatus.RUNNING
            while step.attempts < step.max_attempts:
                step.attempts += 1
                try:
                    step.result = self.tools.call(step.tool_name, step.arguments)
                    step.status = StepStatus.SUCCEEDED
                    step.error = None
                    break
                except Exception as exc:
                    step.error = f"{type(exc).__name__}: {exc}"
                    step.status = StepStatus.FAILED
            if step.status == StepStatus.FAILED and stop_on_error:
                for later in ordered:
                    if later.status == StepStatus.PENDING:
                        later.status = StepStatus.BLOCKED
                        later.error = f"stopped after failure in step {step.step_id}"
                break
        statuses = {step.status for step in plan.steps}
        if statuses.issubset({StepStatus.SUCCEEDED}):
            plan.status = "succeeded"
        elif StepStatus.FAILED in statuses or StepStatus.BLOCKED in statuses:
            plan.status = "needs_attention"
        else:
            plan.status = "pending"
        return plan

    @staticmethod
    def report(plan: TaskPlan) -> dict[str, Any]:
        return {
            "plan_id": plan.plan_id,
            "goal": plan.goal,
            "status": plan.status,
            "steps": [
                {
                    "step_id": step.step_id,
                    "description": step.description,
                    "tool_name": step.tool_name,
                    "status": step.status.value,
                    "attempts": step.attempts,
                    "result": step.result,
                    "error": step.error,
                }
                for step in plan.steps
            ],
        }
