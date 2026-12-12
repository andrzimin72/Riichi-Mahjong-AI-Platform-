"""
director.py

Main orchestrator for the LLM Strategic Director.

Provides a unified interface to:
    - Mode 1: Post-game analysis (GameAnalyzer)
    - Mode 2: Real-time strategic advice (StrategicAdvisor)

Usage:
    from src.llm_director import StrategicDirector

    director = StrategicDirector.from_config("configs/llm_director.yaml")

    # Mode 1: Post-game analysis
    report = director.analyze_game(game_result, metrics)

    # Mode 2: Real-time advice
    if director.should_advise(action_mask, state_dict):
        advice = director.get_advice(snapshot)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .advisor import StrategicAdvisor
from .analyzer import GameAnalyzer
from .cache import SemanticCache
from .state_serializer import StateSerializer, StateSnapshot

logger = logging.getLogger(__name__)


# ==========================================
# LLM client factory
# ==========================================
def create_llm_client(config: Dict[str, Any]) -> Any:
    """
    Create an LLM client based on configuration.

    Supports:
        - "mock": Mock client for testing
        - "vllm": vLLM client for local inference
        - "openai": OpenAI API client (for Mistral via Together AI, etc.)
    """
    backend = config.get("backend", "mock")

    if backend == "mock":
        from .advisor import MockLLMClient
        logger.info("Using mock LLM client")
        return MockLLMClient()

    elif backend == "vllm":
        try:
            from vllm import LLM, SamplingParams
            model_path = config.get("model_path", "mistralai/Mistral-Small-3.1-24B-Instruct-2503")
            quantization = config.get("quantization", "awq")  # 4-bit quantization
            gpu_memory_utilization = config.get("gpu_memory_utilization", 0.9)

            logger.info("Loading vLLM model: %s (quantization=%s)", model_path, quantization)
            llm = LLM(
                model=model_path,
                quantization=quantization,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=config.get("max_model_len", 8192),
            )
            sampling_params = SamplingParams(
                temperature=config.get("temperature", 0.3),
                max_tokens=config.get("max_tokens", 500),
            )

            class VLLMClient:
                def __init__(self, llm, sampling_params):
                    self.llm = llm
                    self.sampling_params = sampling_params

                def generate(self, messages, timeout=None, **kwargs):
                    # Convert messages to prompt format
                    # Mistral chat format: [INST] ... [/INST]
                    prompt = self._format_chat(messages)
                    outputs = self.llm.generate([prompt], self.sampling_params)
                    return outputs[0].outputs[0].text

                def _format_chat(self, messages):
                    parts = []
                    for msg in messages:
                        if msg["role"] == "system":
                            parts.append(f"<<SYS>>\n{msg['content']}\n<</SYS>>\n\n")
                        elif msg["role"] == "user":
                            parts.append(f"[INST] {msg['content']} [/INST]")
                        elif msg["role"] == "assistant":
                            parts.append(f" {msg['content']} ")
                    return "".join(parts)

            return VLLMClient(llm, sampling_params)

        except ImportError:
            logger.warning("vLLM not installed, falling back to mock client")
            from .advisor import MockLLMClient
            return MockLLMClient()

    elif backend == "openai":
        try:
            import openai
            api_key = config.get("api_key")
            model = config.get("model", "mistral-small-latest")
            base_url = config.get("base_url", "https://api.mistral.ai/v1")

            client = openai.OpenAI(api_key=api_key, base_url=base_url)

            class OpenAIClient:
                def __init__(self, client, model):
                    self.client = client
                    self.model = model

                def generate(self, messages, timeout=None, **kwargs):
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        max_tokens=kwargs.get("max_tokens", 500),
                        temperature=kwargs.get("temperature", 0.3),
                    )
                    return response.choices[0].message.content

            return OpenAIClient(client, model)

        except ImportError:
            logger.warning("openai not installed, falling back to mock client")
            from .advisor import MockLLMClient
            return MockLLMClient()

    else:
        raise ValueError(f"Unknown LLM backend: {backend}")


# ==========================================
# Main director class
# ==========================================
class StrategicDirector:
    """
    Main orchestrator for the LLM Strategic Director.

    Provides unified access to:
        - Post-game analysis (Mode 1)
        - Real-time strategic advice (Mode 2)
    """

    def __init__(
        self,
        analyzer: Optional[GameAnalyzer] = None,
        advisor: Optional[StrategicAdvisor] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.analyzer = analyzer
        self.advisor = advisor
        self.config = config or {}

    @classmethod
    def from_config(cls, config_path: str | Path) -> StrategicDirector:
        """Create a StrategicDirector from a YAML config file."""
        config_path = Path(config_path)
        if not config_path.exists():
            logger.warning("Config not found: %s — using mock mode", config_path)
            return cls._mock_mode()

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        if not config.get("enabled", False):
            logger.info("LLM director disabled in config")
            return cls._mock_mode()

        # Create LLM client
        llm_config = config.get("llm", {})
        llm_client = create_llm_client(llm_config)

        # Create analyzer (Mode 1)
        analyzer = None
        if config.get("analyzer", {}).get("enabled", True):
            analyzer = GameAnalyzer(
                llm_client=llm_client,
                max_tokens=config.get("analyzer", {}).get("max_tokens", 1000),
                temperature=config.get("analyzer", {}).get("temperature", 0.5),
            )

        # Create advisor (Mode 2)
        advisor = None
        if config.get("advisor", {}).get("enabled", True):
            cache = None
            if config.get("advisor", {}).get("cache_enabled", True):
                cache = SemanticCache(
                    max_size=config.get("advisor", {}).get("cache_size", 10000),
                    similarity_threshold=config.get("advisor", {}).get("similarity_threshold", 0.85),
                )

            advisor = StrategicAdvisor(
                llm_client=llm_client,
                cache=cache,
                serializer=StateSerializer(
                    include_reasoning_hints=config.get("advisor", {}).get("include_hints", True)
                ),
                enable_cache=config.get("advisor", {}).get("cache_enabled", True),
                include_few_shot=config.get("advisor", {}).get("few_shot", True),
                timeout_seconds=config.get("advisor", {}).get("timeout_seconds", 2.0),
            )

        logger.info(
            "LLM director initialized: analyzer=%s, advisor=%s",
            analyzer is not None, advisor is not None,
        )

        return cls(analyzer=analyzer, advisor=advisor, config=config)

    @classmethod
    def _mock_mode(cls) -> StrategicDirector:
        """Create a director in mock mode (no real LLM)."""
        from .advisor import MockLLMClient
        mock_client = MockLLMClient()
        return cls(
            analyzer=GameAnalyzer(llm_client=mock_client),
            advisor=StrategicAdvisor(
                llm_client=mock_client,
                cache=SemanticCache(max_size=1000),
            ),
            config={"enabled": False, "mode": "mock"},
        )

    # ------------------------------------------------------------------
    # Mode 1: Post-game analysis
    # ------------------------------------------------------------------
    def analyze_game(
        self,
        game_result: Dict[str, Any],
        metrics: Dict[str, Any],
        key_hands: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[str]:
        """
        Generate a post-game analysis report.

        Returns None if analyzer is not available.
        """
        if self.analyzer is None:
            return None
        return self.analyzer.analyze_game(game_result, metrics, key_hands)

    # ------------------------------------------------------------------
    # Mode 2: Real-time advice
    # ------------------------------------------------------------------
    def should_advise(
        self,
        action_mask: List[int],
        state_dict: Dict[str, Any],
    ) -> bool:
        """Determine if this decision point warrants LLM consultation."""
        if self.advisor is None:
            return False
        return self.advisor.should_consult(action_mask, state_dict)

    def get_advice(self, snapshot: StateSnapshot) -> Optional[Dict[str, Any]]:
        """
        Get strategic advice for the given state.

        Returns None if advisor is not available.
        """
        if self.advisor is None:
            return None
        return self.advisor.get_advice(snapshot)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[str, Any]:
        """Return statistics from both analyzer and advisor."""
        stats = {"config": self.config}
        if self.advisor is not None:
            stats["advisor"] = self.advisor.get_stats()
        return stats


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing StrategicDirector...")
    print("=" * 70)

    # Test 1: Mock mode
    print("\n[1/3] Mock mode")
    director = StrategicDirector._mock_mode()
    assert director.analyzer is not None
    assert director.advisor is not None
    print("  ✅ Mock mode initialized")

    # Test 2: Post-game analysis
    print("\n[2/3] Post-game analysis")
    game_result = {"agent_id": "player_0", "rank": 2, "final_score": 28000.0}
    metrics = {
        "total_hands": 8, "wins": 2, "deal_ins": 1,
        "riichi_declarations": 3, "win_rate": 0.25, "deal_in_rate": 0.125,
    }
    report = director.analyze_game(game_result, metrics)
    assert report is not None
    print(f"  ✅ Got analysis ({len(report)} chars)")

    # Test 3: Real-time advice
    print("\n[3/3] Real-time advice")
    from .state_serializer import StateSnapshot
    snapshot = StateSnapshot(
        hand=[0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31, 31],
        discards=[[], [], [], []],
        melds=[[], [], [], []],
        dora_indicators=[4],
        riichi_players=[False, False, False, False],
        honba=0, kyotaku=0, wall_remaining=60,
        bakaze=27, agent_seat=0,
        shanten=0, ukeire=8,
        has_red_five=[False, False, False],
        safe_tiles=[], dangerous_tiles=[],
        legal_actions=[0, 1, 2, 34, 35],
    )

    advice = director.get_advice(snapshot)
    assert advice is not None
    assert "recommended_strategy" in advice
    print(f"  ✅ Got advice: {advice['recommended_strategy']}")
    print(f"     Source: {advice['source']}")

    print("\n" + "=" * 70)
    print("✅ All director tests passed!")
    print("=" * 70)