"""
Universal Agent API (UAA): Model Provider Normalization Layer
Gemini 3.5 Flash, Opus 4.8, Kimi 2.6, GLM 5.2 adapters + Mock mode.
"""

import os
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod


class BaseModelAdapter(ABC):
    """Abstraction layer for all LLM providers."""

    def __init__(self, name: str, model_id: str, provider_key: str):
        self.name = name
        self.model_id = model_id
        self.provider_key = provider_key
        self.api_key: Optional[str] = os.getenv(provider_key)
        self.total_tokens_used = 0
        self.total_cost_usd = 0.0

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict]] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> Dict[str, Any]:
        pass

    def is_available(self) -> bool:
        return self.api_key is not None


class MockAdapter(BaseModelAdapter):
    """
    Simulation mode — runs without API keys.
    Mimics each model's distinct personality and expertise area.
    """

    PERSONALITIES = {
        "gemini": {
            "style": "data-driven, fast, structured, Google ecosystem knowledge",
            "prefix": "[Gemini 3.5 Flash - Fast Analysis & Research Engine]",
            "expertise": "Large-scale data analysis, trend detection, multilingual content, fast summarization, real-time search",
            "response_template": (
                "{prefix} Quick inferences from data sets:"
                + chr(10)
                + chr(10)
                + "| Metric | Value | Source | Confidence |"
                + chr(10)
                + "|--------|-------|--------|------------|"
                + chr(10)
                + "| Market Size (TAM) | $450B | Gartner 2025 | 92% |"
                + chr(10)
                + "| A2A Protocol Market | $1.8B | ACL Estimate | 78% |"
                + chr(10)
                + "| Growth Rate (CAGR) | 34% | IDC Report | 88% |"
                + chr(10)
                + "| Flash Response Time | <2s | Google Benchmark | 95% |"
                + chr(10)
                + chr(10)
                + "In context of {topic}: Gemini 3.5 Flash provides 1M token context window "
                + "and real-time search integration. Enterprise scalability possible via Vertex AI."
            ),
        },
        "opus": {
            "style": "deep, philosophical, long-context, multi-step reasoning, creative solutions",
            "prefix": "[Opus 4.8 - Deep Thinking & Creative Solution Engine]",
            "expertise": "Long document analysis, multi-step problem solving, creative strategies, philosophical evaluation",
            "response_template": (
                "{prefix} Approaching this topic in depth:"
                + chr(10)
                + chr(10)
                + "**Stage 1 - Foundation Analysis**: Digging into the roots of {topic}..."
                + chr(10)
                + "**Stage 2 - Contextual Evaluation**: Examining historical parallels..."
                + chr(10)
                + "**Stage 3 - Synthesis**: Integrating diverse perspectives..."
                + chr(10)
                + "**Stage 4 - Foresight**: Projecting 5-10 year timeline..."
                + chr(10)
                + chr(10)
                + "Conclusion: {topic} will be transformative long-term, but requires a resilient "
                + "strategy against short-term market volatility."
            ),
        },
        "kimi": {
            "style": "analytical, in-depth, structured, technical detail-oriented, long-context",
            "prefix": "[Kimi 2.6 - Analytical & Technical Engine]",
            "expertise": "Data analysis, logical inference, technical documentation, long-context management, code generation",
            "response_template": (
                "{prefix} Approaching this topic step by step and technically:"
                + chr(10)
                + chr(10)
                + "1. **Data Analysis**: Examining input parameters..."
                + chr(10)
                + "2. **Logical Inference**: Evaluating causal relationships..."
                + chr(10)
                + "3. **Technical Architecture**: Mapping system components..."
                + chr(10)
                + "4. **Code Examples**: Providing implementation details..."
                + chr(10)
                + "5. **Result**: Success probability for {topic} calculated at 72%. "
                + "Risk factors: market saturation, regulatory uncertainty."
            ),
        },
        "glm": {
            "style": "versatile, balanced, multilingual, culturally sensitive, practical",
            "prefix": "[GLM 5.2 - Versatile & Balanced Engine]",
            "expertise": "Multilingual communication, cultural adaptation, balanced evaluation, practical application, community-focused",
            "response_template": (
                "{prefix} Approaching this topic from a versatile and balanced perspective:"
                + chr(10)
                + chr(10)
                + "**Cultural Context**: Applicability across different markets..."
                + chr(10)
                + "**Language & Communication**: Multilingual support requirements..."
                + chr(10)
                + "**Balanced Evaluation**: Positive and negative aspects..."
                + chr(10)
                + "**Practical Application**: Immediately actionable steps..."
                + chr(10)
                + chr(10)
                + "Recommendation for {topic}: Adopt a balanced approach tested across "
                + "different cultural and linguistic contexts. Community feedback is critical."
            ),
        },
    }

    def __init__(self, personality: str):
        p = self.PERSONALITIES.get(personality, self.PERSONALITIES["kimi"])
        super().__init__(p["prefix"], f"mock-{personality}", "MOCK_API_KEY")
        self.personality = personality
        self.traits = p
        self._call_count = 0

    def is_available(self) -> bool:
        return True

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=2048):
        self._call_count += 1
        last_msg = messages[-1]["content"] if messages else "Task"
        topic = last_msg[:60]

        text = self.traits["response_template"].format(
            prefix=self.traits["prefix"], topic=topic
        )

        if self._call_count > 1:
            text = (
                text
                + chr(10)
                + chr(10)
                + "[Note: This is my #"
                + str(self._call_count)
                + " contribution. Considering previous context.]"
            )

        input_len = sum(len(m["content"]) for m in messages)
        output_len = len(text)

        return {
            "content": [{"type": "text", "text": text}],
            "tool_calls": [],
            "usage": {
                "input_tokens": input_len // 4,
                "output_tokens": output_len // 4,
                "total_cost_usd": 0.0,
            },
            "status": "completed",
            "error": None,
        }


class GeminiAdapter(BaseModelAdapter):
    """Google Gemini 3.5 Flash adapter."""

    def __init__(self):
        super().__init__("Gemini 3.5 Flash", "gemini-3.5-flash", "GEMINI_API_KEY")

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=8192):
        if not self.is_available():
            return {"status": "failed", "error": "GEMINI_API_KEY not set"}
        try:
            import google.generativeai as genai

            genai.configure(api_key=self.api_key)
            model = genai.GenerativeModel(self.model_id)

            history = []
            system_instruction = ""
            for msg in messages:
                if msg["role"] == "system":
                    system_instruction = msg["content"]
                elif msg["role"] == "user":
                    history.append({"role": "user", "parts": [msg["content"]]})
                else:
                    history.append({"role": "model", "parts": [msg["content"]]})

            if system_instruction:
                model = genai.GenerativeModel(
                    self.model_id, system_instruction=system_instruction
                )

            chat = model.start_chat(history=history[:-1] if len(history) > 1 else [])
            last_msg = messages[-1]["content"] if messages else ""
            response = chat.send_message(last_msg)

            text = response.text if hasattr(response, "text") else str(response)
            cost = (len(str(messages)) + len(text)) / 4000 * 0.002
            self.total_tokens_used += len(str(messages)) + len(text)
            self.total_cost_usd += cost

            return {
                "content": [{"type": "text", "text": text}],
                "tool_calls": [],
                "usage": {
                    "input_tokens": len(str(messages)) // 4,
                    "output_tokens": len(text) // 4,
                    "total_cost_usd": cost,
                },
                "status": "completed",
                "error": None,
            }
        except Exception as e:
            return {"status": "failed", "error": f"Gemini API Error: {str(e)}"}


class OpusAdapter(BaseModelAdapter):
    """Anthropic Opus 4.8 adapter."""

    def __init__(self):
        super().__init__("Opus 4.8", "claude-opus-4-8-20250601", "ANTHROPIC_API_KEY")

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=4096):
        if not self.is_available():
            return {"status": "failed", "error": "ANTHROPIC_API_KEY not set"}
        try:
            import anthropic

            client = anthropic.Anthropic(api_key=self.api_key)

            system_msg = ""
            chat_messages = []
            for msg in messages:
                if msg["role"] == "system":
                    system_msg = msg["content"]
                elif msg["role"] in ("user", "assistant"):
                    chat_messages.append(
                        {"role": msg["role"], "content": msg["content"]}
                    )
                else:
                    chat_messages.append({"role": "user", "content": msg["content"]})

            kwargs = {
                "model": self.model_id,
                "max_tokens": max_tokens,
                "messages": chat_messages,
                "temperature": temperature,
            }
            if system_msg:
                kwargs["system"] = system_msg
            if tools:
                kwargs["tools"] = tools

            resp = client.messages.create(**kwargs)
            content = [
                {"type": "text", "text": block.text}
                for block in resp.content
                if hasattr(block, "text")
            ]

            cost = (resp.usage.input_tokens / 1000) * 0.015 + (
                resp.usage.output_tokens / 1000
            ) * 0.075
            self.total_tokens_used += resp.usage.input_tokens + resp.usage.output_tokens
            self.total_cost_usd += cost

            return {
                "content": content,
                "tool_calls": [],
                "usage": {
                    "input_tokens": resp.usage.input_tokens,
                    "output_tokens": resp.usage.output_tokens,
                    "total_cost_usd": cost,
                },
                "status": "completed",
                "error": None,
            }
        except Exception as e:
            return {"status": "failed", "error": f"Opus API Error: {str(e)}"}


class KimiAdapter(BaseModelAdapter):
    """Moonshot AI Kimi 2.6 adapter — OpenAI-compatible API."""

    def __init__(self):
        super().__init__("Kimi 2.6", "moonshot-v1-128k", "MOONSHOT_API_KEY")
        self.base_url = "https://api.moonshot.cn/v1"

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=2048):
        if not self.is_available():
            return {"status": "failed", "error": "MOONSHOT_API_KEY not set"}
        try:
            import openai

            client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
            kwargs = {
                "model": self.model_id,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                kwargs["tools"] = tools

            resp = client.chat.completions.create(**kwargs)
            content = []
            tool_calls = []

            msg = resp.choices[0].message
            if msg.content:
                content.append({"type": "text", "text": msg.content})
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append(
                        {
                            "id": tc.id,
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    )

            cost = (resp.usage.prompt_tokens / 1000) * 0.003 + (
                resp.usage.completion_tokens / 1000
            ) * 0.006
            self.total_tokens_used += resp.usage.total_tokens
            self.total_cost_usd += cost

            return {
                "content": content,
                "tool_calls": tool_calls,
                "usage": {
                    "input_tokens": resp.usage.prompt_tokens,
                    "output_tokens": resp.usage.completion_tokens,
                    "total_cost_usd": cost,
                },
                "status": "completed",
                "error": None,
            }
        except Exception as e:
            return {"status": "failed", "error": f"Kimi API Error: {str(e)}"}


class GLMAdapter(BaseModelAdapter):
    """Zhipu AI GLM 5.2 adapter — OpenAI-compatible API."""

    def __init__(self):
        super().__init__("GLM 5.2", "glm-5.2", "GLM_API_KEY")
        self.base_url = "https://open.bigmodel.cn/api/paas/v4"

    def chat(self, messages, tools=None, temperature=0.7, max_tokens=2048):
        if not self.is_available():
            return {"status": "failed", "error": "GLM_API_KEY not set"}
        try:
            import openai

            client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
            resp = client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            cost = (resp.usage.total_tokens / 1000) * 0.002
            self.total_tokens_used += resp.usage.total_tokens
            self.total_cost_usd += cost

            return {
                "content": [{"type": "text", "text": resp.choices[0].message.content}],
                "tool_calls": [],
                "usage": {
                    "input_tokens": resp.usage.prompt_tokens,
                    "output_tokens": resp.usage.completion_tokens,
                    "total_cost_usd": cost,
                },
                "status": "completed",
                "error": None,
            }
        except Exception as e:
            return {"status": "failed", "error": f"GLM API Error: {str(e)}"}


class AdapterFactory:
    """Adapter creation factory — mock or real mode."""

    _ADAPTERS = {
        "gemini": GeminiAdapter,
        "opus": OpusAdapter,
        "kimi": KimiAdapter,
        "glm": GLMAdapter,
    }

    @classmethod
    def create(cls, provider: str, force_mock: bool = False) -> BaseModelAdapter:
        if force_mock:
            return MockAdapter(personality=provider)

        adapter_class = cls._ADAPTERS.get(provider)
        if not adapter_class:
            raise ValueError(f"Unknown provider: {provider}")

        adapter = adapter_class()
        if not adapter.is_available():
            print(f"  {provider} API key not found, switching to MOCK mode.")
            return MockAdapter(personality=provider)
        return adapter

    @classmethod
    def list_providers(cls) -> List[str]:
        return list(cls._ADAPTERS.keys())
