"""Editable coding-agent organism.

Trusted execution, model access, accounting, and hard resource limits live
behind the two narrow ports consumed by this package.
"""

from rsi.organism.actions import ActionFormatError, ShellAction, parse_bash_action
from rsi.organism.contracts import (
    CommandResult,
    EnvironmentPort,
    Message,
    ModelPort,
    ModelResponse,
    RunResult,
    ToolCall,
)
from rsi.organism.runtime import (
    OrganismAgent,
    OrganismConfig,
    PromptRenderError,
)

__all__ = [
    "ActionFormatError",
    "CommandResult",
    "EnvironmentPort",
    "Message",
    "ModelPort",
    "ModelResponse",
    "OrganismAgent",
    "OrganismConfig",
    "PromptRenderError",
    "RunResult",
    "ShellAction",
    "ToolCall",
    "parse_bash_action",
]
