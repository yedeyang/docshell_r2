"""DocShell-R1 package."""

from docshell_r1.actions import Action, ActionParser
from docshell_r1.agent import HeuristicDocShellAgent
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.hybrid_selector import HybridSelector
from docshell_r1.llm_agent import LLMConfig, LLMDocShellAgent
from docshell_r1.mineru_answerer import MinerUMarkdownAnswerer
from docshell_r1.workspace import DocumentWorkspace

__all__ = [
    "Action",
    "ActionParser",
    "DocumentWorkspace",
    "EpisodeWorkspace",
    "HeuristicDocShellAgent",
    "HybridSelector",
    "LLMConfig",
    "LLMDocShellAgent",
    "MinerUMarkdownAnswerer",
]

__version__ = "0.1.0"
