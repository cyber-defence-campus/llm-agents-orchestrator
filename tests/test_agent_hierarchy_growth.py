from __future__ import annotations

import asyncio
from types import SimpleNamespace

from agent_framework.services import agent_service, agent_spawner


def test_spawn_persists_clean_brief_but_executes_with_hierarchy(monkeypatch):
    brief = "Sweep the internal subnet and report reachable services."
    registered = {}
    started = {}

    monkeypatch.setattr(
        agent_service,
        "get_agent_hierarchy",
        lambda job_id: [
            {
                "id": "parent-1",
                "name": "Parent",
                "task": "Original parent brief",
                "status": "running",
                "children": [],
            }
        ],
    )

    def capture_registration(agent_state, node_data, job_id):
        registered["state"] = agent_state
        registered["node"] = node_data

    monkeypatch.setattr(agent_service, "register_agent_in_graph", capture_registration)
    monkeypatch.setattr(
        agent_spawner,
        "_agent_starter",
        lambda agent_config, job_config: started.setdefault("config", agent_config)
        and ("child-1", None),
    )
    monkeypatch.setattr(
        agent_spawner,
        "get_tool_names",
        lambda: {"complete_assignment", "dispatch_agent_msg", "run_shell_command", "report_finding"},
    )

    parent = SimpleNamespace(
        agent_id="parent-1",
        context_data={},
        sandbox_info={"job_id": "job-1"},
    )
    result = asyncio.run(
        agent_spawner.spawn_agent(parent_state=parent, name="Child", task=brief)
    )

    assert result["success"] is True
    assert registered["node"]["task"] == brief
    assert registered["state"].original_task == brief
    assert "Current Agent Hierarchy:" in registered["state"].task
    assert brief in registered["state"].task
    assert started["config"]["state"]["original_task"] == brief
    assert "Current Agent Hierarchy:" in started["config"]["state"]["task"]


def test_hierarchy_deduplicates_repeated_delegation_edges(monkeypatch):
    nodes = {
        "root": {"id": "root", "name": "Root", "task": "root brief"},
        "child": {"id": "child", "name": "Child", "task": "child brief"},
        "grandchild": {
            "id": "grandchild",
            "name": "Grandchild",
            "task": "grandchild brief",
        },
    }
    edges = [
        {"type": "delegation", "from": "root", "to": "child"},
        {"type": "delegation", "from": "root", "to": "child"},
        {"type": "delegation", "from": "child", "to": "grandchild"},
        {"type": "delegation", "from": "child", "to": "grandchild"},
    ]

    monkeypatch.setattr(
        agent_service.redis_manager, "get_agent_nodes_by_job_id", lambda job_id: nodes
    )
    monkeypatch.setattr(agent_service.redis_manager, "get_all_edges", lambda: edges)

    hierarchy = agent_service.get_agent_hierarchy("job-1")

    assert len(hierarchy) == 1
    assert len(hierarchy[0]["children"]) == 1
    child = hierarchy[0]["children"][0]
    assert child["id"] == "child"
    assert len(child["children"]) == 1
    assert child["children"][0]["id"] == "grandchild"
    assert agent_service.format_agent_hierarchy(hierarchy).count("Task:") == 3
