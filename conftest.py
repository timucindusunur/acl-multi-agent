"""
Pytest configuration and shared fixtures for the ACL Multi-Agent test suite.

These fixtures build a fresh ACL infrastructure (registry, memory, bus) for each
test so state never leaks between cases. Agent fixtures use force_mock=True so
the whole suite runs offline without API keys.
"""

import pytest

from acl_core import AgentRegistry, SharedMemory, MessageBus
from agents import (
    PlannerAgent,
    ExecutorAgent,
    ValidatorAgent,
    CriticAgent,
    MemoryAgent,
)


@pytest.fixture
def registry():
    """A fresh, empty agent registry."""
    return AgentRegistry()


@pytest.fixture
def memory():
    """A fresh shared-memory store."""
    return SharedMemory()


@pytest.fixture
def bus():
    """A fresh message bus."""
    return MessageBus()


@pytest.fixture
def planner(registry, memory, bus):
    return PlannerAgent(registry, memory, bus, provider="kimi", force_mock=True)


@pytest.fixture
def executor(registry, memory, bus):
    return ExecutorAgent(registry, memory, bus, provider="glm", force_mock=True)


@pytest.fixture
def validator(registry, memory, bus):
    return ValidatorAgent(registry, memory, bus, provider="gemini", force_mock=True)


@pytest.fixture
def critic(registry, memory, bus):
    return CriticAgent(registry, memory, bus, provider="opus", force_mock=True)


@pytest.fixture
def memory_agent(registry, memory, bus):
    return MemoryAgent(registry, memory, bus, provider="kimi", force_mock=True)
