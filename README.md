# ACL — AI Communication Layer v1.0

**Gemini 3.5 Flash, Opus 4.8, Kimi 2.6, GLM 5.2** — A multi-agent platform where 4 different models communicate via AICP protocol, delegate tasks, debate, and reach consensus.

---

## Architecture

```
+-------------------------------------------------------------+
|                    ACL Multi-Agent Platform                  |
+-------------------------------------------------------------+
|  AICP Protocol  ->  Universal Agent API  ->  Agent Network     |
|  (acl_core.py)     (adapters.py)          (agents.py)       |
+-------------------------------------------------------------+
|  Orchestrator: Pipeline | Debate | Parallel | Voting           |
|  (orchestrator.py)                                          |
+-------------------------------------------------------------+
|  Gemini 3.5 Flash  |  Opus 4.8  |  Kimi 2.6  |  GLM 5.2      |
|  (Mock + Real API mode)                                    |
+-------------------------------------------------------------+
```

---

## Model Role Assignment

| Role | Model | Personality | Expertise |
|------|-------|-------------|-----------|
| **Planner** | Kimi 2.6 | Analytical, technical detail-oriented | Planning, task decomposition |
| **Executor** | GLM 5.2 | Versatile, pragmatic | Execution, multilingual communication |
| **Validator** | Gemini 3.5 Flash | Fast, data-driven | Validation, quick analysis |
| **Critic** | Opus 4.8 | Deep, philosophical | Quality assessment, deep analysis |
| **Memory** | Kimi 2.6 | Long-context | Memory management, context compression |

---

## File Structure

| File | Description |
|------|-------------|
| `acl_core.py` | AICP protocol, DID identity, registry, shared memory, message bus |
| `adapters.py` | UAA adapters for 4 models (Mock + Real API) |
| `agents.py` | Planner, Executor, Validator, Critic, Memory agent definitions |
| `orchestrator.py` | Pipeline, Debate, Parallel, Voting orchestration engine |
| `demo.py` | Working demo and CLI interface |
| `conftest.py` | Shared pytest fixtures (registry, memory, bus, agents) |
| `test_acl_core.py` | 39 tests — AICP message roundtrip, identity, registry, memory, bus, sort regression |
| `test_adapters.py` | 18 tests — MockAdapter personalities, AdapterFactory fallback |
| `test_agents.py` | 16 tests — Agent init, think, handler dispatch, role-specific behavior |
| `test_orchestrator.py` | 14 tests — Pipeline, debate, parallel execution, voting |
| `pytest.ini` | Test runner configuration (`-v --tb=short`) |

---

## Quick Start

```bash
# No API key required — runs in mock mode
cd acl_multi_agent
python demo.py full
```

## Run with Real APIs

```bash
# Set API keys
export GEMINI_API_KEY="..."            # Gemini 3.5 Flash
export ANTHROPIC_API_KEY="sk-ant-..."  # Opus 4.8
export MOONSHOT_API_KEY="sk-..."       # Kimi 2.6
export GLM_API_KEY="sk-..."            # GLM 5.2

python demo.py full
```

---

## Demo Commands

```bash
python demo.py pipeline   # Plan -> Execute -> Validate -> Critique -> Memory
python demo.py debate      # Agent-to-agent debate
python demo.py parallel    # 4 agents parallel task execution
python demo.py voting      # Agent-to-agent voting
python demo.py full        # Full workflow
python demo.py all         # All demos sequentially
```

---

## Testing

93 tests covering the full stack — no API keys required (all tests use mock mode).

```bash
# Run entire suite
pytest

# Run a single test file
pytest test_acl_core.py

# Run a specific test class
pytest test_acl_core.py::TestSharedMemory -v

# Run only the sort regression test
pytest test_acl_core.py::TestSharedMemory::test_search_relevant_regression_sort_with_equal_scores -v
```

### Test Coverage

| Test File | Tests | What's Covered |
|-----------|-------|----------------|
| `test_acl_core.py` | 39 | AICPMessage serialization, AgentIdentity DID/signing, AgentRegistry discovery/reputation, SharedMemory episodic/semantic/search, MessageBus delivery/dedup/callbacks, **sort bug regression** |
| `test_adapters.py` | 18 | MockAdapter 4-provider parametrize, call counting, context notes, empty input, unknown personality fallback, AdapterFactory mock/real/error paths |
| `test_agents.py` | 16 | ACLAgent init registration, think/send pipeline, Planner plan creation + agent assignment with fallback, Executor task + handler reply, Validator verdict, Critic quality score, Memory compress + knowledge graph |
| `test_orchestrator.py` | 14 | Pipeline 5-phase output + cost tracking, Debate thesis/antithesis/consensus, Parallel ThreadPoolExecutor + validation, Voting counts + majority logic |

### The Regression Test

`test_search_relevant_regression_sort_with_equal_scores` locks in the fix for a runtime crash where `SharedMemory.search_relevant` called `sort(reverse=True)` on `(float, dict)` tuples. When two memories scored equally, Python tried to compare the dicts as a tiebreaker and raised `TypeError`. The test inserts two identical memories and verifies the search returns both without crashing.

---

## Development Tools

### Code Quality

```bash
# Lint (ruff)
ruff check *.py           # check only
ruff check --fix *.py     # auto-fix unused imports, f-string issues

# Format (black)
black --check *.py        # check only
black *.py                # reformat all files

# Syntax check
python -m py_compile *.py # verify all files compile
```

### Health Check

```bash
# Quick health overview — syntax, lint, format, runtime
python -m py_compile acl_core.py adapters.py agents.py orchestrator.py demo.py
ruff check *.py
black --check *.py
python demo.py full       # runtime smoke test
```

---

## Technical Details

### AICP Protocol

```json
{
  "header": {
    "message_id": "msg_...",
    "sender": "did:acl:mainnet:0x...",
    "receiver": "did:acl:mainnet:0x...",
    "signature": "0x..."
  },
  "context": {
    "session_id": "session_...",
    "transaction_limits": {"max_tokens": 1500, "max_cost_usd": 0.05}
  },
  "payload": {
    "type": "task_delegation",
    "action": "analyze_market",
    "parameters": {...}
  }
}
```

### Trust and Reputation System

```
R_new = alpha * R_old + (1-alpha) * (S * V)
alpha = 0.90 (historical weight)
S = Transaction satisfaction score
V = Validator trust level
```

### Message Bus

At-least-once delivery with deduplication. Messages are identified by `(message_id, receiver)` pairs. Subscribers receive callbacks synchronously on send; exceptions are swallowed so a faulty subscriber never breaks delivery.

### Shared Memory

Three-layer architecture:
- **Episodic** — Short-term session memory with versioned entries and temporal decay scoring
- **Semantic** — Key-value store with conflict merge (lists concatenate, dicts union, scalars overwrite)
- **Vector** — Embedding storage (schema ready, simulation via keyword matching)

---

## License

MIT License
