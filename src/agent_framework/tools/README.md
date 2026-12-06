# Tool registry and capabilities

[registry.py](registry.py) owns tool registration and emits the XML prompt and
structured schemas from the same registry. Built-in imports are listed in
[`__init__.py`](__init__.py). [loader.py](loader.py) handles external modules.

## Registration

A tool uses `@register_tool`. Its schema can live in a sibling `tool_def.xml`;
when no matching XML definition exists, the registry derives schema metadata
from the Python function. The `sandbox_execution` flag defaults to true and
describes where the tool is expected to execute. To remove a built-in tool,
remove its registration or import and update callers that reference its name.

## Capability boundaries

Default schema selection follows `AGENT_SANDBOX_MODE` and can exclude named
tools. A fixed capability set uses the explicit `only` allowlist in
`get_tools_prompt` and `get_tools_schema`. The registry applies that allowlist
as supplied, so the caller owns the capability decision. Prompt and schema
selection determine the tools presented to a model. Execution uses the
separate checks in [executor.py](executor.py).

The registry's exclusion test is in
[test_tool_exclusion.py](../../../tests/test_tool_exclusion.py).
