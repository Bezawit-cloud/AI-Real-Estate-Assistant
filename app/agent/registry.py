"""Combined tool registry for the future agent loop."""

from __future__ import annotations

from collections.abc import Callable

from sqlalchemy.orm import Session

from app.agent.action_tools import ACTION_TOOL_NAMES, build_action_tools
from app.agent.real_estate_tools import (
    PROPERTY_TOOL_NAMES,
    build_property_tools,
)
from app.agent.tools import ToolRegistry

AGENT_TOOL_NAMES = PROPERTY_TOOL_NAMES | ACTION_TOOL_NAMES


def build_agent_tool_registry(
    *,
    session_factory: Callable[[], Session] | None = None,
) -> ToolRegistry:
    """Register all five currently implemented tools with one allow-list."""
    registry = ToolRegistry(allowed_tools=AGENT_TOOL_NAMES)
    tools = [
        *build_property_tools(session_factory=session_factory),
        *build_action_tools(session_factory=session_factory),
    ]
    for tool in tools:
        registry.register(tool)
    return registry
