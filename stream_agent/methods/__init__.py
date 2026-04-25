"""Revision methods: how the agent reacts to a user injection."""
from stream_agent.methods.absorber import RevisionAbsorber
from stream_agent.methods.full_restart import FullRestartMethod
from stream_agent.methods.naive import NaiveAbsorber
from stream_agent.methods.ignore import IgnoreMethod
from stream_agent.methods.checkpoint import CheckpointMethod
from stream_agent.methods.oracle import OracleMethod
from stream_agent.methods.langgraph_interrupt import LangGraphInterruptMethod

__all__ = [
    "RevisionAbsorber", "FullRestartMethod", "NaiveAbsorber", "IgnoreMethod",
    "CheckpointMethod", "OracleMethod", "LangGraphInterruptMethod",
]
