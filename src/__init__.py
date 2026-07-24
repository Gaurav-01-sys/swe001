"""mini-swe-rag – Simple RAG + mini-SWE-agent style coding agent."""

from .agent import MiniSWERAGAgent, AgentConfig
from .rag import SimpleRAG
from .environment import LocalEnvironment, DockerEnvironment
from .model import (
    MockModel,
    NVIDIAChatModel,
    AzureOpenAIModel,
    OpenAICompatibleModel,
)

__all__ = [
    "MiniSWERAGAgent",
    "AgentConfig",
    "SimpleRAG",
    "LocalEnvironment",
    "DockerEnvironment",
    "MockModel",
    "NVIDIAChatModel",
    "AzureOpenAIModel",
    "OpenAICompatibleModel",
]
