"""
ACL Core: AI Communication Protocol (AICP) Implementation
Agent identity, message schema, registry, shared memory, and messaging infrastructure.
"""

import json
import uuid
import hashlib
import time
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from enum import Enum


class MessageType(Enum):
    TASK_DELEGATION = "task_delegation"
    TASK_RESULT = "task_result"
    VERIFICATION_CHALLENGE = "verification_challenge"
    CONSENSUS_VOTE = "consensus_vote"
    MEMORY_UPDATE = "memory_update"
    ACK = "ack"


@dataclass
class AICPMessage:
    """AICP v1.0 message format — DID-based, signable, state-carrying."""

    message_id: str
    sender: str  # did:acl:mainnet:...
    receiver: str  # did:acl:mainnet:...
    payload: Dict[str, Any]
    msg_type: MessageType
    parent_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    session_id: Optional[str] = None
    signature: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "header": {
                "message_id": self.message_id,
                "parent_id": self.parent_id,
                "sender": self.sender,
                "receiver": self.receiver,
                "timestamp": self.timestamp,
                "protocol_version": "AICP/1.0",
                "signature": self.signature or "",
            },
            "context": {
                "session_id": self.session_id or str(uuid.uuid4()),
            },
            "payload": {"type": self.msg_type.value, **self.payload},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AICPMessage":
        header = data["header"]
        payload = dict(data["payload"])
        msg_type = MessageType(payload.pop("type"))
        return cls(
            message_id=header["message_id"],
            sender=header["sender"],
            receiver=header["receiver"],
            payload=payload,
            msg_type=msg_type,
            parent_id=header.get("parent_id"),
            timestamp=header["timestamp"],
            session_id=data["context"].get("session_id"),
            signature=header.get("signature"),
        )

    def sign(self, identity: "AgentIdentity") -> "AICPMessage":
        """Simulated Ed25519 signing using hash-based challenge."""
        payload_str = json.dumps(self.payload, sort_keys=True, ensure_ascii=False)
        self.signature = identity.sign(
            f"{self.message_id}:{self.sender}:{self.receiver}:{payload_str}"
        )
        return self


class AgentIdentity:
    """Cryptographic agent identity — compliant with DID standards."""

    def __init__(self, name: str, provider: str):
        self.name = name
        self.provider = provider
        # did:acl:<network>:<pubkey-hash>
        self.did = f"did:acl:mainnet:{hashlib.sha256(f'{name}:{provider}:{uuid.uuid4()}'.encode()).hexdigest()[:40]}"
        self.capabilities: List[str] = []
        self.reputation: float = 1.0
        self.public_key = hashlib.sha256(self.did.encode()).hexdigest()[:64]

    def sign(self, message: str) -> str:
        return hashlib.sha256(
            f"{self.did}:{self.public_key}:{message}".encode()
        ).hexdigest()

    def verify(self, message: str, signature: str) -> bool:
        return self.sign(message) == signature


class AgentRegistry:
    """Decentralized agent discovery and registry."""

    def __init__(self):
        self._agents: Dict[str, AgentIdentity] = {}
        self._capabilities_index: Dict[str, List[str]] = {}
        self._reputation_log: Dict[str, List[Dict]] = {}

    def register(self, agent: AgentIdentity):
        self._agents[agent.did] = agent
        for cap in agent.capabilities:
            self._capabilities_index.setdefault(cap, []).append(agent.did)
        self._reputation_log[agent.did] = []

    def discover(
        self, capability: str, min_reputation: float = 0.0
    ) -> List[AgentIdentity]:
        dids = self._capabilities_index.get(capability, [])
        return [
            self._agents[did]
            for did in dids
            if did in self._agents and self._agents[did].reputation >= min_reputation
        ]

    def get_agent(self, did: str) -> Optional[AgentIdentity]:
        return self._agents.get(did)

    def update_reputation(self, did: str, score: float, validator_did: str):
        if did not in self._agents:
            return
        alpha = 0.90  # Historical weight
        old = self._agents[did].reputation
        # R_new = alpha * R_old + (1-alpha) * (S * V)
        # V = 1.0 (validator trust — simplified)
        new_rep = alpha * old + (1 - alpha) * (score * 1.0)
        self._agents[did].reputation = max(0.0, min(1.0, new_rep))
        self._reputation_log[did].append(
            {
                "timestamp": time.time(),
                "score": score,
                "validator": validator_did,
                "new_reputation": self._agents[did].reputation,
            }
        )


class SharedMemory:
    """
    Multi-layered shared memory architecture:
    - Episodic: Short-term session memory (Redis simulation)
    - Semantic: Knowledge graph and summaries (PostgreSQL/Graph simulation)
    - Vector: Embedding vectors for similarity search
    """

    def __init__(self):
        self._episodic: Dict[str, List[Dict[str, Any]]] = {}
        self._semantic: Dict[str, Any] = {}
        self._vector: Dict[str, List[float]] = {}
        self._version_counter: Dict[str, int] = {}

    def store_episodic(self, session_id: str, memory: Dict[str, Any]) -> str:
        mem_id = str(uuid.uuid4())
        entry = {
            **memory,
            "id": mem_id,
            "timestamp": time.time(),
            "session_id": session_id,
            "version": self._version_counter.get(session_id, 0) + 1,
        }
        self._episodic.setdefault(session_id, []).append(entry)
        self._version_counter[session_id] = entry["version"]
        return mem_id

    def get_episodic(self, session_id: str) -> List[Dict[str, Any]]:
        return sorted(
            self._episodic.get(session_id, []),
            key=lambda x: x["timestamp"],
            reverse=True,
        )

    def store_semantic(self, key: str, value: Any, source_agent: str = ""):
        self._semantic[key] = {
            "value": value,
            "source": source_agent,
            "timestamp": time.time(),
            "version": self._version_counter.get(key, 0) + 1,
        }
        self._version_counter[key] = self._semantic[key]["version"]

    def get_semantic(self, key: str) -> Optional[Any]:
        entry = self._semantic.get(key)
        return entry["value"] if entry else None

    def search_relevant(
        self, session_id: str, query: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Simple keyword matching + temporal proximity (vector DB simulation)."""
        memories = self.get_episodic(session_id)
        if not memories:
            return []

        query_lower = query.lower()
        scored = []
        for mem in memories:
            text = json.dumps(mem, ensure_ascii=False).lower()
            # Simple TF similarity
            score = sum(1 for word in query_lower.split() if word in text)
            # Temporal decay
            age = time.time() - mem["timestamp"]
            time_score = 1.0 / (1.0 + age / 3600)  # 1 hour half-life
            scored.append((score * time_score, mem))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def semantic_merge(self, key: str, new_value: Any, agent_did: str) -> Any:
        """Semantic merge on conflict (simplified)."""
        existing = self._semantic.get(key)
        if not existing:
            self.store_semantic(key, new_value, agent_did)
            return new_value

        # Simple merge: concatenate lists, update dicts
        old_val = existing["value"]
        if isinstance(old_val, list) and isinstance(new_value, list):
            merged = old_val + [v for v in new_value if v not in old_val]
        elif isinstance(old_val, dict) and isinstance(new_value, dict):
            merged = {**old_val, **new_value}
        else:
            merged = new_value  # New value wins

        self.store_semantic(key, merged, agent_did)
        return merged


class MessageBus:
    """Asynchronous messaging infrastructure — Kafka simulation (at-least-once)."""

    def __init__(self):
        self._queues: Dict[str, List[AICPMessage]] = {}
        self._subscribers: Dict[str, List[Callable]] = {}
        self._delivered: set = set()  # At-least-once deduplication

    def send(self, message: AICPMessage):
        receiver = message.receiver
        dedup_key = f"{message.message_id}:{receiver}"
        if dedup_key in self._delivered:
            return

        self._queues.setdefault(receiver, []).append(message)
        self._delivered.add(dedup_key)

        # Async notification
        for callback in self._subscribers.get(receiver, []):
            try:
                callback(message)
            except Exception:
                pass

    def subscribe(self, did: str, callback: Callable):
        self._subscribers.setdefault(did, []).append(callback)

    def get_inbox(self, did: str, clear: bool = False) -> List[AICPMessage]:
        inbox = self._queues.get(did, [])
        if clear:
            self._queues[did] = []
        return list(inbox)

    def clear_inbox(self, did: str):
        self._queues[did] = []

    def wait_for_message(
        self,
        did: str,
        msg_type: Optional[MessageType] = None,
        timeout: float = 5.0,
        poll_interval: float = 0.1,
    ) -> Optional[AICPMessage]:
        """Blocking wait for specific message type."""
        import time as t

        elapsed = 0.0
        while elapsed < timeout:
            inbox = self.get_inbox(did)
            for msg in inbox:
                if msg_type is None or msg.msg_type == msg_type:
                    return msg
            t.sleep(poll_interval)
            elapsed += poll_interval
        return None
