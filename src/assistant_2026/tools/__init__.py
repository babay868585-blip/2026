"""Tools exposed to the 2026 voice agent."""

from .github import github
from .nvidia import consult_nvidia

__all__ = ["consult_nvidia", "github"]
