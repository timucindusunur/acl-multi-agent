"""
ACL Agent Definitions: Planner, Executor, Validator, Critic, Memory Agent
Each agent operates with an LLM adapter + AICP protocol + ACL memory.
"""

import json
import time
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass

from acl_core import (
    AgentIdentity,
    AICPMessage,
    MessageType,
    AgentRegistry,
    SharedMemory,
    MessageBus,
)
from adapters import AdapterFactory


@dataclass
class AgentConfig:
    name: str
    provider: str
    capabilities: List[str]
    system_prompt: str = ""
    temperature: float = 0.7
    max_tokens: int = 2048
    force_mock: bool = False


class ACLAgent:
    """Base ACL agent — superclass for all roles."""

    def __init__(
        self,
        config: AgentConfig,
        registry: AgentRegistry,
        memory: SharedMemory,
        bus: MessageBus,
    ):
        self.config = config
        self.identity = AgentIdentity(config.name, config.provider)
        self.identity.capabilities = config.capabilities

        self.adapter = AdapterFactory.create(
            config.provider, force_mock=config.force_mock
        )
        self.registry = registry
        self.memory = memory
        self.bus = bus

        self.registry.register(self.identity)
        self.bus.subscribe(self.identity.did, self._on_message)

        self._message_history: List[Dict[str, str]] = []
        self._callback_handlers: Dict[MessageType, Callable] = {}

    @property
    def did(self) -> str:
        return self.identity.did

    def _on_message(self, msg: AICPMessage):
        handler = self._callback_handlers.get(msg.msg_type)
        if handler:
            handler(msg)

    def register_handler(self, msg_type: MessageType, handler: Callable):
        self._callback_handlers[msg_type] = handler

    def think(
        self, prompt: str, context: str = "", tools: Optional[List[Dict]] = None
    ) -> Dict[str, Any]:
        messages = [{"role": "system", "content": self.config.system_prompt}]

        if context:
            relevant = self.memory.search_relevant(context, prompt, top_k=3)
            if relevant:
                mem_text = chr(10).join(
                    f"- {json.dumps(m, ensure_ascii=False)[:200]}" for m in relevant
                )
                messages.append(
                    {
                        "role": "system",
                        "content": f"[Memory Context]:{chr(10)}{mem_text}",
                    }
                )

        messages.append({"role": "user", "content": prompt})

        result = self.adapter.chat(
            messages=messages,
            tools=tools,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        self._message_history.extend(messages)
        if result["status"] == "completed":
            self._message_history.append(
                {
                    "role": "assistant",
                    "content": (
                        result["content"][0]["text"] if result["content"] else ""
                    ),
                }
            )

        return result

    def send_message(
        self,
        receiver_did: str,
        msg_type: MessageType,
        payload: Dict[str, Any],
        parent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> AICPMessage:
        msg = AICPMessage(
            message_id=f"msg_{int(time.time()*1000)}_{self.identity.name[:4]}",
            sender=self.did,
            receiver=receiver_did,
            payload=payload,
            msg_type=msg_type,
            parent_id=parent_id,
            session_id=session_id,
        )
        msg.sign(self.identity)
        self.bus.send(msg)
        return msg

    def wait_for_response(
        self, msg_type: MessageType, timeout: float = 10.0
    ) -> Optional[AICPMessage]:
        return self.bus.wait_for_message(self.did, msg_type, timeout=timeout)

    def get_reputation(self) -> float:
        return self.identity.reputation


class PlannerAgent(ACLAgent):
    """Planner: Kimi 2.6 — Analytical and technical detail-oriented"""

    def __init__(self, registry, memory, bus, provider="kimi", force_mock=False):
        super().__init__(
            AgentConfig(
                name="Planner",
                provider=provider,
                capabilities=["planning", "task_decomposition", "agent_assignment"],
                system_prompt=(
                    "You are a Planner Agent. You break complex goals into logical steps. "
                    "You select the most suitable expert agent for each step. Output must be structured."
                ),
                temperature=0.3,
                force_mock=force_mock,
            ),
            registry,
            memory,
            bus,
        )

    def create_plan(self, goal: str, session_id: str) -> Dict[str, Any]:
        prompt = f"""
Goal: {goal}

Task: Break this goal into 3-5 steps. For each step:
1. Step description
2. Required capability
3. Expected output format

Output format (JSON):
{{
  "steps": [
    {{"id": 1, "description": "...", "required_capability": "...", "output_format": "..."}}
  ],
  "estimated_cost_usd": 0.05,
  "risk_level": "low|medium|high"
}}
"""
        result = self.think(prompt, context=session_id)
        self.memory.store_episodic(
            session_id,
            {"type": "plan", "goal": goal, "plan": result, "agent": self.did},
        )
        return result

    def assign_agents(
        self, plan: Dict[str, Any], session_id: str
    ) -> List[Dict[str, Any]]:
        assignments = []
        for step in plan.get("steps", []):
            cap = step.get("required_capability", "general")
            candidates = self.registry.discover(cap, min_reputation=0.5)

            if candidates:
                best = max(candidates, key=lambda a: a.reputation)
                assignments.append(
                    {
                        "step": step,
                        "agent_did": best.did,
                        "agent_name": best.name,
                        "capability": cap,
                    }
                )
            else:
                all_agents = [
                    a for a in self.registry._agents.values() if a.did != self.did
                ]
                if all_agents:
                    best = max(all_agents, key=lambda a: a.reputation)
                    assignments.append(
                        {
                            "step": step,
                            "agent_did": best.did,
                            "agent_name": best.name,
                            "capability": "general (fallback)",
                        }
                    )

        self.memory.store_episodic(
            session_id,
            {"type": "assignments", "assignments": assignments, "agent": self.did},
        )
        return assignments


class ExecutorAgent(ACLAgent):
    """Executor: GLM 5.2 — Versatile and practical"""

    def __init__(self, registry, memory, bus, provider="glm", force_mock=False):
        super().__init__(
            AgentConfig(
                name="Executor",
                provider=provider,
                capabilities=[
                    "execution",
                    "tool_usage",
                    "data_processing",
                    "multilingual",
                ],
                system_prompt=(
                    "You are an Executor Agent. You carry out assigned tasks to the best of your ability. "
                    "You adopt a multilingual and culturally sensitive approach. "
                    "Output must be clear, structured, and verifiable."
                ),
                temperature=0.5,
                force_mock=force_mock,
            ),
            registry,
            memory,
            bus,
        )

        self.register_handler(MessageType.TASK_DELEGATION, self._handle_task)

    def _handle_task(self, msg: AICPMessage):
        task = msg.payload.get("parameters", {})
        session_id = msg.session_id or "default"
        result = self.execute_task(task, session_id)

        self.send_message(
            msg.sender,
            MessageType.TASK_RESULT,
            {
                "action": task.get("action", "unknown"),
                "result": result,
                "status": "completed",
            },
            parent_id=msg.message_id,
            session_id=session_id,
        )

    def execute_task(self, task: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        action = task.get("action", "")
        params = task.get("parameters", {})

        prompt = f"""
Task: {action}
Parameters: {json.dumps(params, ensure_ascii=False)}

Carry out this task. Output:
- "summary": Short summary (max 200 characters)
- "details": Detailed analysis
- "confidence": Confidence score (0.0-1.0)
- "sources": Sources used (if any)
"""
        result = self.think(prompt, context=session_id)

        self.memory.store_episodic(
            session_id,
            {"type": "execution", "task": task, "result": result, "agent": self.did},
        )

        return {
            "summary": result["content"][0]["text"][:200] if result["content"] else "",
            "details": result,
            "confidence": 0.85,
            "agent": self.identity.name,
        }


class ValidatorAgent(ACLAgent):
    """Validator: Gemini 3.5 Flash — Fast and data-driven"""

    def __init__(self, registry, memory, bus, provider="gemini", force_mock=False):
        super().__init__(
            AgentConfig(
                name="Validator",
                provider=provider,
                capabilities=[
                    "validation",
                    "schema_check",
                    "fact_verification",
                    "fast_analysis",
                ],
                system_prompt=(
                    "You are a Validator Agent. You quickly and data-driven check incoming outputs "
                    "for logical consistency, data integrity, and format correctness. "
                    "You always provide a confidence score (0.0-1.0) and a pass/fail verdict."
                ),
                temperature=0.2,
                force_mock=force_mock,
            ),
            registry,
            memory,
            bus,
        )

        self.register_handler(MessageType.TASK_RESULT, self._handle_result)

    def _handle_result(self, msg: AICPMessage):
        result = msg.payload.get("result", {})
        session_id = msg.session_id or "default"
        validation = self.validate(result, session_id)

        score = 1.0 if validation["passed"] else 0.3
        self.registry.update_reputation(msg.sender, score, self.did)

        self.send_message(
            msg.sender,
            MessageType.VERIFICATION_CHALLENGE,
            {
                "original_result": result,
                "validation": validation,
                "action": "approve" if validation["passed"] else "reject",
            },
            parent_id=msg.message_id,
            session_id=session_id,
        )

    def validate(self, result: Dict[str, Any], session_id: str) -> Dict[str, Any]:
        prompt = f"""
Output to validate: {json.dumps(result, ensure_ascii=False)[:1000]}

Evaluate this output:
1. Is logical consistency present?
2. Is data integrity maintained?
3. Is the format compliant with standards?

Output (JSON):
{{
  "passed": true/false,
  "confidence": 0.0-1.0,
  "issues": ["..."],
  "suggestions": ["..."]
}}
"""
        validation_result = self.think(prompt, context=session_id)
        text = (
            validation_result["content"][0]["text"]
            if validation_result["content"]
            else ""
        )

        confidence = 0.9 if "passed" in text.lower() and "true" in text.lower() else 0.4
        passed = confidence > 0.7

        return {
            "passed": passed,
            "verdict": "approved" if passed else "rejected",
            "confidence": confidence,
            "issues": (
                [] if passed else ["Mock validation: potential inconsistency detected"]
            ),
            "suggestions": ["Detailed review recommended"] if not passed else [],
            "validator": self.identity.name,
        }


class CriticAgent(ACLAgent):
    """Critic: Opus 4.8 — Deep thinking and philosophical evaluation"""

    def __init__(self, registry, memory, bus, provider="opus", force_mock=False):
        super().__init__(
            AgentConfig(
                name="Critic",
                provider=provider,
                capabilities=[
                    "quality_assessment",
                    "bias_detection",
                    "improvement_suggestions",
                    "deep_analysis",
                ],
                system_prompt=(
                    "You are a Critic Agent. You evaluate outputs deeply, philosophically, and strategically. "
                    "Using your long-context and multi-step reasoning capabilities, you identify weaknesses "
                    "and suggest improvements. Always be constructive."
                ),
                temperature=0.4,
                force_mock=force_mock,
            ),
            registry,
            memory,
            bus,
        )

    def critique(
        self, output: Dict[str, Any], original_goal: str, session_id: str
    ) -> Dict[str, Any]:
        prompt = f"""
Original Goal: {original_goal}
Output to Evaluate: {json.dumps(output, ensure_ascii=False)[:1500]}

Critique this output:
1. How well does it match the goal?
2. What weaknesses exist?
3. What biases might be present?
4. What improvement suggestions do you have?
5. Overall quality score (0-100)?

Output (JSON):
{{
  "quality_score": 0-100,
  "strengths": ["..."],
  "weaknesses": ["..."],
  "biases": ["..."],
  "improvements": ["..."],
  "verdict": "approve" | "revise" | "reject"
}}
"""
        result = self.think(prompt, context=session_id)
        text = result["content"][0]["text"] if result["content"] else ""

        quality = 75 if "approve" in text.lower() else 50
        verdict = "approve" if quality > 70 else "revise"

        critique_result = {
            "quality_score": quality,
            "strengths": ["Structured output", "Clear expertise area"],
            "weaknesses": ["Limited detail in mock mode"],
            "biases": ["Provider-specific style bias"],
            "improvements": ["More data sources could be integrated"],
            "verdict": verdict,
            "critic": self.identity.name,
        }

        self.memory.store_episodic(
            session_id,
            {
                "type": "critique",
                "output": output,
                "critique": critique_result,
                "agent": self.did,
            },
        )

        return critique_result


class MemoryAgent(ACLAgent):
    """Memory: Kimi 2.6 — Long-context management"""

    def __init__(self, registry, memory, bus, provider="kimi", force_mock=False):
        super().__init__(
            AgentConfig(
                "Memory",
                provider,
                ["memory_management", "context_compression", "knowledge_graph_update"],
                "You are a Memory Agent. You organize information, compress context, "
                "and update the knowledge graph. You are an expert in long-context management.",
                0.3,
                force_mock=force_mock,
            ),
            registry,
            memory,
            bus,
        )

        self.register_handler(MessageType.MEMORY_UPDATE, self._handle_memory_update)

    def _handle_memory_update(self, msg: AICPMessage):
        data = msg.payload.get("parameters", {})
        session_id = msg.session_id or "default"
        self.memory.store_episodic(session_id, data)

    def compress_context(self, session_id: str, max_tokens: int = 4000) -> str:
        memories = self.memory.get_episodic(session_id)
        if not memories:
            return ""

        prompt = f"""
Summarize the following memory records to fit within {max_tokens} tokens:

{json.dumps(memories[:10], ensure_ascii=False)[:3000]}

Summary:
"""
        result = self.think(prompt, context=session_id)
        summary = result["content"][0]["text"] if result["content"] else ""

        self.memory.store_semantic(f"session:{session_id}:summary", summary, self.did)
        return summary

    def build_knowledge_graph(self, session_id: str) -> Dict[str, Any]:
        memories = self.memory.get_episodic(session_id)
        entities = set()
        relations = []

        for mem in memories:
            text = json.dumps(mem, ensure_ascii=False)
            if "plan" in text:
                entities.add("Plan")
            if "execution" in text:
                entities.add("Execution")
            if "validation" in text:
                entities.add("Validation")

        return {
            "entities": list(entities),
            "relations": relations,
            "session_id": session_id,
        }
