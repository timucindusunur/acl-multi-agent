"""
Tests for orchestrator.py: pipeline, debate, voting, parallel execution.

All tests use force_mock=True so the suite runs fully offline.
"""

import pytest

from orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Orchestrator initialization
# ---------------------------------------------------------------------------


class TestOrchestratorInit:
    def test_creates_all_five_agents(self):
        orch = Orchestrator(force_mock=True)

        assert set(orch.agents.keys()) == {
            "planner",
            "executor",
            "validator",
            "critic",
            "memory",
        }

    def test_new_session_increments(self):
        orch = Orchestrator(force_mock=True)
        s1 = orch.new_session()
        s2 = orch.new_session()

        assert s1 != s2
        assert "session_" in s1
        assert "session_" in s2


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class TestPipeline:
    def test_run_pipeline_returns_all_phases(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_pipeline("Analyze the market")

        assert "session_id" in result
        assert "final" in result
        assert len(result["steps"]) == 5

        phase_names = [s["phase"] for s in result["steps"]]
        assert phase_names == ["plan", "execute", "validate", "critique", "memory"]

    def test_run_pipeline_final_verdict(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_pipeline("Test goal")

        verdict = result["final"]["final_verdict"]
        assert verdict in ("approved", "needs_revision")

    def test_run_pipeline_tracks_cost(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_pipeline("Test goal")

        assert result["final"]["total_cost_usd"] >= 0.0
        assert result["final"]["total_tokens"] >= 0

    def test_run_pipeline_with_explicit_session_id(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_pipeline("Goal", session_id="my_session")

        assert result["session_id"] == "my_session"
        assert result["final"]["session_id"] == "my_session"


# ---------------------------------------------------------------------------
# Debate
# ---------------------------------------------------------------------------


class TestDebate:
    def test_run_debate_returns_consensus(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_debate(
            topic="Should we invest in AI?",
            thesis_agents=["planner", "executor"],
            antithesis_agents=["critic"],
        )

        assert "consensus" in result
        assert result["consensus"]["position"] in ("pro", "con", "neutral")
        assert len(result["theses"]) >= 1
        assert len(result["antitheses"]) >= 1

    def test_run_debate_unknown_agents_skipped(self):
        """Agents that don't exist in the orchestrator should be silently skipped."""
        orch = Orchestrator(force_mock=True)
        result = orch.run_debate(
            topic="Test",
            thesis_agents=["planner", "nonexistent"],
            antithesis_agents=["critic"],
        )

        assert len(result["theses"]) == 1  # only planner, nonexistent skipped


# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------


class TestParallel:
    def test_run_parallel_returns_results_for_all_tasks(self):
        orch = Orchestrator(force_mock=True)
        tasks = [
            {"action": "task_a", "agent": "executor"},
            {"action": "task_b", "agent": "executor"},
        ]
        results = orch.run_parallel(tasks)

        assert len(results) == 2
        assert all(r["status"] == "success" for r in results)

    def test_run_parallel_includes_validation(self):
        orch = Orchestrator(force_mock=True)
        tasks = [{"action": "validate_me", "agent": "executor"}]
        results = orch.run_parallel(tasks)

        assert results[0].get("validation") is not None

    def test_run_parallel_with_unknown_agent_falls_back_to_executor(self):
        orch = Orchestrator(force_mock=True)
        tasks = [{"action": "test", "agent": "nonexistent"}]
        results = orch.run_parallel(tasks)

        assert len(results) == 1
        assert results[0]["status"] == "success"


# ---------------------------------------------------------------------------
# Voting
# ---------------------------------------------------------------------------


class TestVoting:
    def test_run_voting_returns_counts(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_voting(
            proposal="Launch MVP in Q1",
            voters=["kimi", "glm", "gemini", "opus"],
        )

        summary = result["summary"]
        assert summary["yes"] + summary["no"] + summary["abstain"] == 4
        assert "passed" in summary

    def test_run_voting_majority_yes_passes(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_voting(
            proposal="Good proposal",
            voters=["kimi", "glm", "gemini"],  # all vote yes in mock
        )

        assert result["summary"]["passed"] is True

    def test_run_voting_unknown_voter_skipped(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_voting(
            proposal="Test",
            voters=["kimi", "nonexistent"],
        )

        assert len(result["votes"]) == 1  # only kimi

    def test_run_voting_each_vote_has_reasoning(self):
        orch = Orchestrator(force_mock=True)
        result = orch.run_voting(
            proposal="Test proposal",
            voters=["kimi", "opus"],
        )

        for vote in result["votes"]:
            assert "reasoning" in vote
            assert len(vote["reasoning"]) > 0
