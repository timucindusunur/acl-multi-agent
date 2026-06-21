"""
Tests for acl_core.py: AICP protocol, agent identity, registry, shared memory,
message bus.

Includes a regression test for the search_relevant sort bug that previously
crashed the demo at runtime (acl_core.py:203).
"""

import time

import pytest

from acl_core import (
    AgentIdentity,
    AICPMessage,
    MessageType,
    AgentRegistry,
    SharedMemory,
    MessageBus,
)


# ---------------------------------------------------------------------------
# AICPMessage
# ---------------------------------------------------------------------------


class TestAICPMessage:
    def _make_message(self, **overrides):
        defaults = dict(
            message_id="msg_001",
            sender="did:acl:mainnet:sender",
            receiver="did:acl:mainnet:receiver",
            payload={"action": "analyze_market"},
            msg_type=MessageType.TASK_DELEGATION,
        )
        defaults.update(overrides)
        return AICPMessage(**defaults)

    def test_to_dict_includes_header_context_payload(self):
        msg = self._make_message()
        d = msg.to_dict()

        assert "header" in d
        assert "context" in d
        assert "payload" in d
        assert d["header"]["sender"] == "did:acl:mainnet:sender"
        assert d["header"]["protocol_version"] == "AICP/1.0"

    def test_payload_embeds_message_type(self):
        msg = self._make_message()
        d = msg.to_dict()
        assert d["payload"]["type"] == "task_delegation"
        assert d["payload"]["action"] == "analyze_market"

    def test_roundtrip_to_dict_then_from_dict_preserves_fields(self):
        msg = self._make_message(session_id="session_xyz")
        roundtripped = AICPMessage.from_dict(msg.to_dict())

        assert roundtripped.message_id == msg.message_id
        assert roundtripped.sender == msg.sender
        assert roundtripped.receiver == msg.receiver
        assert roundtripped.msg_type == msg.msg_type
        assert roundtripped.payload == msg.payload
        assert roundtripped.session_id == "session_xyz"

    def test_from_dict_strips_type_from_payload(self):
        d = {
            "header": {
                "message_id": "m1",
                "sender": "s",
                "receiver": "r",
                "timestamp": 1.0,
            },
            "context": {"session_id": "s1"},
            "payload": {"type": "consensus_vote", "value": 5},
        }
        msg = AICPMessage.from_dict(d)
        assert msg.msg_type == MessageType.CONSENSUS_VOTE
        # The "type" key is consumed, not kept in the payload.
        assert "type" not in msg.payload
        assert msg.payload["value"] == 5

    def test_sign_then_verify_roundtrip(self):
        identity = AgentIdentity("Alice", "kimi")
        msg = self._make_message(sender=identity.did)
        msg.sign(identity)

        assert msg.signature is not None
        assert identity.verify(
            f"{msg.message_id}:{msg.sender}:{msg.receiver}:"
            f'{__import__("json").dumps(msg.payload, sort_keys=True, ensure_ascii=False)}',
            msg.signature,
        )


# ---------------------------------------------------------------------------
# AgentIdentity
# ---------------------------------------------------------------------------


class TestAgentIdentity:
    def test_did_format(self):
        identity = AgentIdentity("Planner", "kimi")
        assert identity.did.startswith("did:acl:mainnet:")
        # 40-char hex pubkey hash suffix.
        suffix = identity.did.split(":")[-1]
        assert len(suffix) == 40

    def test_each_identity_is_unique(self):
        a = AgentIdentity("Planner", "kimi")
        b = AgentIdentity("Planner", "kimi")
        assert a.did != b.did  # uuid salt makes them unique

    def test_sign_is_deterministic_for_same_message(self):
        identity = AgentIdentity("Planner", "kimi")
        sig1 = identity.sign("hello")
        sig2 = identity.sign("hello")
        assert sig1 == sig2

    def test_verify_rejects_tampered_message(self):
        identity = AgentIdentity("Planner", "kimi")
        sig = identity.sign("original")
        assert identity.verify("original", sig) is True
        assert identity.verify("tampered", sig) is False


# ---------------------------------------------------------------------------
# AgentRegistry
# ---------------------------------------------------------------------------


class TestAgentRegistry:
    def test_register_and_get_agent(self, registry):
        agent = AgentIdentity("Planner", "kimi")
        agent.capabilities = ["planning"]
        registry.register(agent)

        found = registry.get_agent(agent.did)
        assert found is agent

    def test_discover_by_capability(self, registry):
        planner = AgentIdentity("Planner", "kimi")
        planner.capabilities = ["planning", "task_decomposition"]
        executor = AgentIdentity("Executor", "glm")
        executor.capabilities = ["execution"]
        registry.register(planner)
        registry.register(executor)

        planners = registry.discover("planning")
        assert planners == [planner]

    def test_discover_filters_by_min_reputation(self, registry):
        good = AgentIdentity("Good", "kimi")
        good.capabilities = ["execution"]
        good.reputation = 0.8
        poor = AgentIdentity("Poor", "glm")
        poor.capabilities = ["execution"]
        poor.reputation = 0.2
        registry.register(good)
        registry.register(poor)

        found = registry.discover("execution", min_reputation=0.5)
        assert found == [good]

    def test_discover_unknown_capability_returns_empty(self, registry):
        assert registry.discover("nonexistent") == []

    def test_update_reputation_exponential_moving_average(self, registry):
        agent = AgentIdentity("Executor", "glm")
        agent.capabilities = ["execution"]
        registry.register(agent)
        original = agent.reputation

        registry.update_reputation(agent.did, score=1.0, validator_did="v")

        # R_new = 0.9 * R_old + 0.1 * (1.0 * 1.0)
        expected = 0.9 * original + 0.1 * 1.0
        assert agent.reputation == pytest.approx(expected)

    def test_update_reputation_clamps_to_unit_interval(self, registry):
        agent = AgentIdentity("Executor", "glm")
        agent.capabilities = ["execution"]
        registry.register(agent)
        agent.reputation = 1.0

        registry.update_reputation(agent.did, score=1.0, validator_did="v")
        assert agent.reputation <= 1.0

    def test_update_reputation_unknown_did_is_noop(self, registry):
        registry.update_reputation("did:acl:mainnet:ghost", score=1.0, validator_did="v")
        assert registry.get_agent("did:acl:mainnet:ghost") is None


# ---------------------------------------------------------------------------
# SharedMemory
# ---------------------------------------------------------------------------


class TestSharedMemory:
    def test_store_and_get_episodic(self, memory):
        mem_id = memory.store_episodic("s1", {"content": "first memory"})
        retrieved = memory.get_episodic("s1")

        assert len(retrieved) == 1
        assert retrieved[0]["id"] == mem_id
        assert retrieved[0]["content"] == "first memory"
        assert retrieved[0]["version"] == 1

    def test_episodic_version_counter_increments(self, memory):
        memory.store_episodic("s1", {"content": "a"})
        memory.store_episodic("s1", {"content": "b"})
        versions = [e["version"] for e in memory.get_episodic("s1")]

        # Two writes -> versions 1 and 2, regardless of sort order.
        assert sorted(versions) == [1, 2]

    def test_get_episodic_empty_session(self, memory):
        assert memory.get_episodic("unknown_session") == []

    def test_store_and_get_semantic(self, memory):
        memory.store_semantic("key1", {"value": 42}, source_agent="did:abc")
        assert memory.get_semantic("key1") == {"value": 42}

    def test_get_semantic_missing_key(self, memory):
        assert memory.get_semantic("missing") is None

    def test_search_relevant_empty_session_returns_empty(self, memory):
        assert memory.search_relevant("s1", "query") == []

    def test_search_relevant_returns_top_k(self, memory):
        for i in range(5):
            memory.store_episodic("s1", {"content": f"market analysis item {i}"})

        results = memory.search_relevant("s1", "market", top_k=2)
        assert len(results) == 2

    def test_search_relevant_keyword_matching_ranks_relevant_first(self, memory):
        memory.store_episodic("s1", {"content": "unrelated note about weather"})
        memory.store_episodic("s1", {"content": "deep market analysis with data"})

        results = memory.search_relevant("s1", "market analysis")
        assert "market" in results[0]["content"]

    def test_search_relevant_no_keyword_match_returns_all_by_recency(self, memory):
        memory.store_episodic("s1", {"content": "alpha"})
        memory.store_episodic("s1", {"content": "beta"})

        results = memory.search_relevant("s1", "zzznomatch")
        assert len(results) == 2

    def test_search_relevant_regression_sort_with_equal_scores(self, memory):
        """
        REGRESSION: search_relevant previously called scored.sort(reverse=True)
        on a list of (float, dict) tuples. When two memories scored equally,
        Python tried to compare the dicts as a tiebreaker and raised
        TypeError: '<' not supported between instances of 'dict' and 'dict'.

        This case (identical memory contents -> identical scores) must not crash.
        """
        memory.store_episodic("s1", {"content": "duplicate market analysis"})
        memory.store_episodic("s1", {"content": "duplicate market analysis"})

        results = memory.search_relevant("s1", "market analysis")
        assert len(results) == 2  # would have raised TypeError before the fix

    def test_semantic_merge_lists_concatenates_without_duplicates(self, memory):
        memory.store_semantic("list_key", ["a", "b"], source_agent="agent1")
        merged = memory.semantic_merge("list_key", ["b", "c"], agent_did="agent2")

        assert merged == ["a", "b", "c"]

    def test_semantic_merge_dicts_unions_keys(self, memory):
        memory.store_semantic("dict_key", {"x": 1}, source_agent="agent1")
        merged = memory.semantic_merge("dict_key", {"y": 2}, agent_did="agent2")

        assert merged == {"x": 1, "y": 2}

    def test_semantic_merge_new_value_wins_for_scalars(self, memory):
        memory.store_semantic("scalar", 10, source_agent="agent1")
        merged = memory.semantic_merge("scalar", 99, agent_did="agent2")

        assert merged == 99

    def test_semantic_merge_creates_key_if_absent(self, memory):
        merged = memory.semantic_merge("brand_new", {"k": 1}, agent_did="agent")
        assert merged == {"k": 1}
        assert memory.get_semantic("brand_new") == {"k": 1}


# ---------------------------------------------------------------------------
# MessageBus
# ---------------------------------------------------------------------------


class TestMessageBus:
    def _make_message(self, msg_id="m1", receiver="did:recip"):
        return AICPMessage(
            message_id=msg_id,
            sender="did:sender",
            receiver=receiver,
            payload={"action": "test"},
            msg_type=MessageType.TASK_DELEGATION,
        )

    def test_send_and_get_inbox(self, bus):
        msg = self._make_message()
        bus.send(msg)

        inbox = bus.get_inbox("did:recip")
        assert len(inbox) == 1
        assert inbox[0] is msg

    def test_get_inbox_clear_empties_queue(self, bus):
        bus.send(self._make_message())
        inbox = bus.get_inbox("did:recip", clear=True)

        assert len(inbox) == 1
        assert bus.get_inbox("did:recip") == []

    def test_send_deduplicates_same_message_id(self, bus):
        """At-least-once delivery dedup: same message delivered only once."""
        msg = self._make_message(msg_id="dup")
        bus.send(msg)
        bus.send(msg)  # identical id + receiver

        assert len(bus.get_inbox("did:recip")) == 1

    def test_send_distinct_messages_are_not_deduplicated(self, bus):
        bus.send(self._make_message(msg_id="a"))
        bus.send(self._make_message(msg_id="b"))

        assert len(bus.get_inbox("did:recip")) == 2

    def test_subscribe_callback_invoked_on_send(self, bus):
        received = []
        bus.subscribe("did:recip", lambda m: received.append(m))

        msg = self._make_message()
        bus.send(msg)

        assert received == [msg]

    def test_subscribe_callback_exception_is_swallowed(self, bus):
        """A faulty subscriber must not break delivery."""

        def bad_callback(_msg):
            raise RuntimeError("boom")

        captured = []
        bus.subscribe("did:recip", bad_callback)
        bus.subscribe("did:recip", lambda m: captured.append(m))

        bus.send(self._make_message())  # must not raise

        assert len(captured) == 1

    def test_clear_inbox(self, bus):
        bus.send(self._make_message())
        bus.clear_inbox("did:recip")

        assert bus.get_inbox("did:recip") == []

    def test_wait_for_message_returns_matching_type(self, bus):
        msg = self._make_message()
        msg.msg_type = MessageType.TASK_RESULT
        bus.send(msg)

        found = bus.wait_for_message("did:recip", msg_type=MessageType.TASK_RESULT, timeout=1.0)
        assert found is msg

    def test_wait_for_message_returns_none_on_timeout(self, bus):
        start = time.time()
        found = bus.wait_for_message(
            "did:recip", msg_type=MessageType.CONSENSUS_VOTE, timeout=0.3
        )
        elapsed = time.time() - start

        assert found is None
        assert elapsed >= 0.3
