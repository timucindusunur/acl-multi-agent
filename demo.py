"""
ACL Multi-Agent Platform — Working Demo
Gemini 3.5 Flash, Opus 4.8, Kimi 2.6, GLM 5.2 communicate with each other.
"""

import json
import sys
from orchestrator import Orchestrator


def print_banner():
    print("""
+==================================================================+
|           ACL — AI Communication Layer v1.0                       |
|                                                                   |
|   Gemini 3.5 Flash  |  Opus 4.8  |  Kimi 2.6  |  GLM 5.2        |
|                                                                   |
|   Protocol: AICP/1.0  |  Mode: MOCK (no API key required)        |
+==================================================================+
""")


def demo_pipeline():
    print_banner()
    orch = Orchestrator(force_mock=True)
    goal = (
        "Create market analysis and MVP strategy for AI Communication Protocol (AICP)"
    )
    result = orch.run_pipeline(goal)
    print("\nDETAILED RESULT (JSON):")
    print(json.dumps(result["final"], indent=2, ensure_ascii=False))
    return result


def demo_debate():
    print_banner()
    orch = Orchestrator(force_mock=True)
    topic = "Should we raise $2M seed investment for the ACL platform?"
    result = orch.run_debate(
        topic=topic, thesis_agents=["glm", "gemini"], antithesis_agents=["opus", "kimi"]
    )
    print("\nDETAILED RESULT (JSON):")
    print(json.dumps(result["consensus"], indent=2, ensure_ascii=False))
    return result


def demo_parallel():
    print_banner()
    orch = Orchestrator(force_mock=True)
    tasks = [
        {
            "action": "Calculate market size (TAM)",
            "parameters": {"region": "global", "year": 2025},
            "agent": "gemini",
        },
        {
            "action": "Perform competitor analysis",
            "parameters": {"competitors": ["MCP", "A2A", "AutoGen"]},
            "agent": "kimi",
        },
        {
            "action": "Propose revenue model",
            "parameters": {"model": "SaaS+Marketplace"},
            "agent": "glm",
        },
        {
            "action": "Evaluate security risks",
            "parameters": {"scope": "enterprise"},
            "agent": "opus",
        },
    ]
    results = orch.run_parallel(tasks)
    print("\nDETAILED RESULTS:")
    for r in results:
        print(f"\n[{r['agent']}] Task #{r['index']+1}:")
        if r["status"] == "success":
            print(f"  Summary: {r['result']['summary'][:100]}...")
            print(
                f"  Validation: {'VALID' if r['validation']['passed'] else 'INVALID'}"
            )
        else:
            print(f"  Error: {r.get('error', 'Unknown')}")
    return results


def demo_voting():
    print_banner()
    orch = Orchestrator(force_mock=True)
    proposal = "Release ACL protocol under open source (Apache 2.0) license"
    result = orch.run_voting(
        proposal=proposal, voters=["kimi", "glm", "gemini", "opus"]
    )
    print("\nDETAILED RESULT (JSON):")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    return result


def demo_full_workflow():
    print_banner()
    orch = Orchestrator(force_mock=True)
    session_id = orch.new_session()

    print("\n" + "=" * 60)
    print("FULL WORKFLOW DEMO")
    print("=" * 60)

    print("\nPHASE 1: Pipeline (Strategy Creation)")
    goal = "Create 12-month product roadmap for ACL platform"
    pipeline_result = orch.run_pipeline(goal, session_id=session_id)

    print("\nPHASE 2: Parallel Analysis (4 experts simultaneously)")
    tasks = [
        {"action": "Technical architecture assessment", "agent": "kimi"},
        {"action": "Market opportunity analysis", "agent": "glm"},
        {"action": "Data-driven growth projection", "agent": "gemini"},
        {"action": "Ethics and security audit", "agent": "opus"},
    ]
    parallel_results = orch.run_parallel(tasks, session_id=session_id)

    print("\nPHASE 3: Debate (Investment Decision)")
    debate_result = orch.run_debate(
        topic="Should we start the investment round now?",
        thesis_agents=["glm", "gemini"],
        antithesis_agents=["opus", "kimi"],
        session_id=session_id,
    )

    print("\nPHASE 4: Voting (Roadmap Approval)")
    vote_result = orch.run_voting(
        proposal="Launch MVP in Q1, start seed round in Q2",
        voters=["kimi", "glm", "gemini", "opus"],
        session_id=session_id,
    )

    print("\n" + "=" * 60)
    print("FULL WORKFLOW SUMMARY")
    print("=" * 60)
    print(f"Session: {session_id}")
    print(f"Pipeline Verdict: {pipeline_result['final']['final_verdict']}")
    success_count = sum(1 for r in parallel_results if r["status"] == "success")
    print(f"Parallel Tasks: {success_count}/4 successful")
    print(f"Debate Consensus: {debate_result['consensus']['position']}")
    vote_status = "APPROVED" if vote_result["summary"]["passed"] else "REJECTED"
    print(f"Voting Result: {vote_status}")
    print(
        f"Total Tokens: {sum(a.adapter.total_tokens_used for a in orch.agents.values())}"
    )
    print(
        f"Total Cost: ${sum(a.adapter.total_cost_usd for a in orch.agents.values()):.4f}"
    )

    return {
        "session_id": session_id,
        "pipeline": pipeline_result,
        "parallel": parallel_results,
        "debate": debate_result,
        "voting": vote_result,
    }


def main():
    if len(sys.argv) < 2:
        print("""
Usage: python demo.py <command>

Commands:
  pipeline    -> Classic Plan->Execute->Validate->Critique->Memory
  debate      -> Agent-to-agent debate
  parallel    -> 4 agents parallel task execution
  voting      -> Agent-to-agent voting
  full        -> Full workflow (all combined)
  all         -> Run all demos sequentially

Example: python demo.py full
""")
        return

    cmd = sys.argv[1].lower()

    if cmd == "pipeline":
        demo_pipeline()
    elif cmd == "debate":
        demo_debate()
    elif cmd == "parallel":
        demo_parallel()
    elif cmd == "voting":
        demo_voting()
    elif cmd == "full":
        demo_full_workflow()
    elif cmd == "all":
        demo_pipeline()
        print("\n" + "=" * 60 + "\n")
        demo_debate()
        print("\n" + "=" * 60 + "\n")
        demo_parallel()
        print("\n" + "=" * 60 + "\n")
        demo_voting()
    else:
        print(f"Unknown command: {cmd}")
        print("Valid commands: pipeline, debate, parallel, voting, full, all")


if __name__ == "__main__":
    main()
