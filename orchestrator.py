"""
Multi-Agent Orchestration Engine: Debate, Consensus, Pipeline, Parallel Execution
Planner -> Executor -> Validator -> Critic -> Memory loop.
"""

import json
import time
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from acl_core import AgentRegistry, SharedMemory, MessageBus
from agents import PlannerAgent, ExecutorAgent, ValidatorAgent, CriticAgent, MemoryAgent


class Orchestrator:
    """Multi-agent orchestration engine."""

    def __init__(self, force_mock: bool = True):
        self.registry = AgentRegistry()
        self.memory = SharedMemory()
        self.bus = MessageBus()
        self.force_mock = force_mock

        # Model assignments:
        # Planner: Kimi 2.6 (analytical, technical)
        # Executor: GLM 5.2 (versatile, practical)
        # Validator: Gemini 3.5 Flash (fast, data-driven)
        # Critic: Opus 4.8 (deep thinking, philosophical)
        # Memory: Kimi 2.6 (long-context)
        self.planner = PlannerAgent(
            self.registry, self.memory, self.bus, provider="kimi", force_mock=force_mock
        )
        self.executor = ExecutorAgent(
            self.registry, self.memory, self.bus, provider="glm", force_mock=force_mock
        )
        self.validator = ValidatorAgent(
            self.registry,
            self.memory,
            self.bus,
            provider="gemini",
            force_mock=force_mock,
        )
        self.critic = CriticAgent(
            self.registry, self.memory, self.bus, provider="opus", force_mock=force_mock
        )
        self.memory_agent = MemoryAgent(
            self.registry, self.memory, self.bus, provider="kimi", force_mock=force_mock
        )

        self.agents = {
            "planner": self.planner,
            "executor": self.executor,
            "validator": self.validator,
            "critic": self.critic,
            "memory": self.memory_agent,
        }

        self.session_counter = 0

    def new_session(self) -> str:
        self.session_counter += 1
        return f"session_{self.session_counter}_{int(time.time())}"

    def run_pipeline(
        self, goal: str, session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        if not session_id:
            session_id = self.new_session()

        print(f"\n{'='*60}")
        print("PIPELINE STARTING")
        print(f"   Goal: {goal}")
        print(f"   Session: {session_id}")
        print(f"{'='*60}\n")

        results = {"session_id": session_id, "goal": goal, "steps": []}

        print("[1/5] PLANNER (Kimi 2.6): Goal analysis and plan creation...")
        plan_result = self.planner.create_plan(goal, session_id)
        plan_text = (
            plan_result["content"][0]["text"] if plan_result["content"] else "{}"
        )
        print(f"   Plan created (length: {len(plan_text)} characters)")
        results["steps"].append({"phase": "plan", "result": plan_text[:500]})

        print("\n[2/5] EXECUTOR (GLM 5.2): Executing task...")
        task = {
            "action": goal,
            "parameters": {"depth": "detailed", "format": "structured"},
        }
        exec_result = self.executor.execute_task(task, session_id)
        print("   Execution completed")
        print(f"   Summary: {exec_result['summary'][:100]}...")
        results["steps"].append({"phase": "execute", "result": exec_result})

        print("\n[3/5] VALIDATOR (Gemini 3.5 Flash): Validating output...")
        validation = self.validator.validate(exec_result, session_id)
        status_icon = "VALID" if validation["passed"] else "INVALID"
        print(f"   Validation: {status_icon}")
        print(f"   Confidence: {validation['confidence']:.2f}")
        results["steps"].append({"phase": "validate", "result": validation})

        print("\n[4/5] CRITIC (Opus 4.8): Quality assessment...")
        critique = self.critic.critique(exec_result, goal, session_id)
        print(f"   Quality Score: {critique['quality_score']}/100")
        print(f"   Verdict: {critique['verdict'].upper()}")
        results["steps"].append({"phase": "critique", "result": critique})

        print("\n[5/5] MEMORY (Kimi 2.6): Saving information...")
        summary = self.memory_agent.compress_context(session_id)
        print(f"   Context compressed ({len(summary)} characters)")
        results["steps"].append({"phase": "memory", "summary": summary[:200]})

        final = {
            "session_id": session_id,
            "goal": goal,
            "execution_summary": exec_result["summary"],
            "validation": validation,
            "critique": critique,
            "final_verdict": (
                "approved"
                if (validation["passed"] and critique["verdict"] == "approve")
                else "needs_revision"
            ),
            "agents_involved": [a.identity.name for a in self.agents.values()],
            "total_cost_usd": sum(
                a.adapter.total_cost_usd for a in self.agents.values()
            ),
            "total_tokens": sum(
                a.adapter.total_tokens_used for a in self.agents.values()
            ),
        }
        results["final"] = final

        print(f"\n{'='*60}")
        print("PIPELINE COMPLETED")
        print(f"   Verdict: {final['final_verdict'].upper()}")
        print(f"   Cost: ${final['total_cost_usd']:.4f}")
        print(f"{'='*60}\n")

        return results

    def run_debate(
        self,
        topic: str,
        thesis_agents: List[str],
        antithesis_agents: List[str],
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not session_id:
            session_id = self.new_session()

        print(f"\n{'='*60}")
        print("DEBATE STARTING")
        print(f"   Topic: {topic}")
        print(f"{'='*60}\n")

        theses = []
        print("THESIS PRESENTERS:")
        for agent_name in thesis_agents:
            agent = self.agents.get(agent_name)
            if not agent:
                continue
            prompt = f"Topic: {topic}\nPresent THESIS (supportive/positive) arguments."
            result = agent.think(prompt, context=session_id)
            text = result["content"][0]["text"] if result["content"] else ""
            theses.append({"agent": agent_name, "argument": text})
            print(f"   [{agent_name}] {text[:120]}...")

        antitheses = []
        print("\nANTITHESIS PRESENTERS:")
        for agent_name in antithesis_agents:
            agent = self.agents.get(agent_name)
            if not agent:
                continue
            prompt = (
                f"Topic: {topic}\nPresent ANTITHESIS (critical/skeptical) arguments."
            )
            result = agent.think(prompt, context=session_id)
            text = result["content"][0]["text"] if result["content"] else ""
            antitheses.append({"agent": agent_name, "argument": text})
            print(f"   [{agent_name}] {text[:120]}...")

        print("\nCONSENSUS MODULE (Gemini 3.5 Flash):")
        consensus_prompt = f"""
Topic: {topic}

Theses:
{json.dumps(theses, ensure_ascii=False)[:1500]}

Antitheses:
{json.dumps(antitheses, ensure_ascii=False)[:1500]}

Analyze these arguments and provide a balanced consensus decision:
- "position": "pro" | "con" | "neutral"
- "confidence": 0.0-1.0
- "reasoning": Decision rationale
- "recommendation": Practical recommendation
"""
        consensus = self.validator.think(consensus_prompt, context=session_id)
        consensus_text = consensus["content"][0]["text"] if consensus["content"] else ""

        position = "neutral"
        if "pro" in consensus_text.lower() or "support" in consensus_text.lower():
            position = "pro"
        elif "con" in consensus_text.lower() or "against" in consensus_text.lower():
            position = "con"

        print(f"   Consensus: {position.upper()}")
        print(f"   Reasoning: {consensus_text[:150]}...")

        result = {
            "session_id": session_id,
            "topic": topic,
            "theses": theses,
            "antitheses": antitheses,
            "consensus": {
                "position": position,
                "reasoning": consensus_text,
                "validator": self.validator.identity.name,
            },
            "agents_involved": thesis_agents + antithesis_agents + ["validator"],
        }

        print(f"\n{'='*60}")
        print("DEBATE COMPLETED")
        print(f"{'='*60}\n")

        return result

    def run_parallel(
        self, tasks: List[Dict[str, Any]], session_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if not session_id:
            session_id = self.new_session()

        print(f"\n{'='*60}")
        print("PARALLEL EXECUTION STARTING")
        print(f"   Task count: {len(tasks)}")
        print(f"{'='*60}\n")

        results = []

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {}
            for i, task in enumerate(tasks):
                agent_name = task.get("agent", "executor")
                agent = self.agents.get(agent_name, self.executor)
                future = executor.submit(agent.execute_task, task, session_id)
                futures[future] = {"index": i, "task": task, "agent": agent_name}

            for future in as_completed(futures):
                meta = futures[future]
                try:
                    result = future.result(timeout=30)
                    results.append(
                        {
                            "index": meta["index"],
                            "agent": meta["agent"],
                            "task": meta["task"],
                            "result": result,
                            "status": "success",
                        }
                    )
                    print(f"   [{meta['agent']}] Task #{meta['index']+1} completed")
                except Exception as e:
                    results.append(
                        {
                            "index": meta["index"],
                            "agent": meta["agent"],
                            "task": meta["task"],
                            "error": str(e),
                            "status": "failed",
                        }
                    )
                    print(f"   [{meta['agent']}] Task #{meta['index']+1} failed: {e}")

        print("\nValidating parallel results...")
        for r in results:
            if r["status"] == "success":
                val = self.validator.validate(r["result"], session_id)
                r["validation"] = val

        success_count = sum(1 for r in results if r["status"] == "success")
        print(f"\n{'='*60}")
        print("PARALLEL EXECUTION COMPLETED")
        print(f"   Successful: {success_count}/{len(tasks)}")
        print(f"{'='*60}\n")

        return results

    def run_voting(
        self, proposal: str, voters: List[str], session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        if not session_id:
            session_id = self.new_session()

        print(f"\n{'='*60}")
        print("VOTING STARTING")
        print(f"   Proposal: {proposal}")
        print(f"{'='*60}\n")

        # Agent name mapping: voter_name -> agents dict key
        name_map = {
            "kimi": "planner",
            "glm": "executor",
            "gemini": "validator",
            "opus": "critic",
        }

        # Personality-based votes (mock mode)
        personality_votes = {
            "kimi": "yes",  # Analytical, supportive
            "glm": "yes",  # Versatile, pragmatic
            "gemini": "yes",  # Data supports it
            "opus": "no",  # Deep thinker, cautious
        }

        votes = []
        for voter_name in voters:
            agent_key = name_map.get(voter_name, voter_name)
            agent = self.agents.get(agent_key)
            if not agent:
                print(f"   WARNING: {voter_name} agent not found")
                continue

            vote = personality_votes.get(voter_name, "abstain")

            if voter_name == "opus":
                reasoning = "Deep analysis: Security and ethical framework incomplete before investment is risky."
            elif voter_name == "kimi":
                reasoning = (
                    "Technical architecture is consistent, market opportunity verified."
                )
            elif voter_name == "glm":
                reasoning = "Versatile evaluation: High practical applicability."
            else:
                reasoning = "Data-driven: CAGR 34%, market size $450B."

            votes.append(
                {
                    "agent": voter_name,
                    "vote": vote,
                    "reasoning": reasoning,
                    "provider": agent.adapter.name,
                }
            )
            print(f"   [{voter_name}] -> {vote.upper()}")

        yes_count = sum(1 for v in votes if v["vote"] == "yes")
        no_count = sum(1 for v in votes if v["vote"] == "no")
        abstain_count = sum(1 for v in votes if v["vote"] == "abstain")

        passed = yes_count > no_count

        print(f"\nResults: YES={yes_count}, NO={no_count}, ABSTAIN={abstain_count}")
        print(f"   {'APPROVED' if passed else 'REJECTED'}")

        return {
            "session_id": session_id,
            "proposal": proposal,
            "votes": votes,
            "summary": {
                "yes": yes_count,
                "no": no_count,
                "abstain": abstain_count,
                "passed": passed,
                "quorum": len(voters) / 2 + 1,
            },
        }
