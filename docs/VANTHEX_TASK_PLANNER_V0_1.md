# VANTHEX Task Planner v0.1

The planner executes explicit, bounded plans. It does not let model-generated prose execute shell commands or Python. Each side effect must be represented by a registered tool handler.

## Example

~~~python
from vanthex_algorithm.runtime import Tool, ToolRegistry, TaskPlanner

tools = ToolRegistry()
tools.register(Tool(
    name="lookup_status",
    description="Look up a service status",
    handler=lambda args: {"service": args["service"], "healthy": True},
))
planner = TaskPlanner(tools, max_steps=8)

plan = planner.create_plan("Check the API service", [
    {
        "step_id": "lookup",
        "description": "Query API health",
        "tool_name": "lookup_status",
        "arguments": {"service": "api"},
    },
    {
        "step_id": "summarize",
        "description": "Prepare the result summary",
        "depends_on": ["lookup"],
    },
])
completed = planner.execute(plan)
print(planner.report(completed))
~~~

## Guarantees and limits

- Validates unique step IDs, dependency references and dependency cycles.
- Executes steps in dependency order.
- Supports at most three attempts per tool step.
- Blocks downstream steps when dependencies fail.
- Produces a structured execution report.
- Tools are explicit allow-listed handlers. The planner never evaluates generated code.
- Tool handlers remain responsible for argument validation, authorization, audit logs, idempotency and timeouts.
- A plan step without a tool is only an acknowledged bookkeeping step; it does not perform real work.
- This version has no LLM-based planner prompt, persistent plan journal, parallel execution, compensation/rollback or human approval workflow. Those require separate implementation and testing.
