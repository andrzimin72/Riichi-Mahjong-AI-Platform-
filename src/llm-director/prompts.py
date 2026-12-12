"""
prompts.py

Prompt templates for Mistral Small 3.x (24B) integration.

Design principles:
    - System prompts establish the LLM's role as a Mahjong expert
    - Few-shot examples show expected output format
    - Structured output (JSON) for reliable parsing
    - Chain-of-thought for better reasoning
    - MJAI tile notation for consistency with the rest of the project

Modes:
    - ANALYST:  Post-game analysis (Mode 1)
    - ADVISOR:  Real-time strategic advice (Mode 2)
    - CRITIQUE: Decision critique
    - EXPLAINER: Decision explanation (Mode 3)
"""

from __future__ import annotations

from typing import Any, Dict, List


# ======================================================================
# System prompts
# ======================================================================
ANALYST_SYSTEM_PROMPT = """You are an expert Riichi Mahjong analyst. Your task is to analyze completed games and provide strategic insights.

You understand:
- Tile efficiency (shanten, ukeire)
- Defensive play (genbutsu, suji, kabe)
- Hand building (yakuman patterns, hand value optimization)
- Game theory (when to push vs fold, riichi timing)
- Opponent reading (inferring waits from discards)

Be concise, specific, and actionable. Cite specific tiles and turns when possible.
Output in English. Use MJAI tile notation (1m-9m, 1p-9p, 1s-9s, E/S/W/N, P/F/C)."""


ADVISOR_SYSTEM_PROMPT = """You are an expert Riichi Mahjong strategic advisor. You're helping an AI agent make high-level strategic decisions during a game.

You will receive a game state snapshot and must provide strategic guidance.

IMPORTANT:
- Think step by step
- Consider all relevant factors (hand value, defensive safety, opponent behavior, game state)
- Output structured JSON with your analysis and recommendation
- Be decisive — don't hedge excessively
- Your advice is one input to the agent's decision; the agent may override based on its own evaluation

Output format (JSON):
{
  "situation_assessment": "1-2 sentence summary of the current situation",
  "key_factors": ["list of 3-5 most important factors"],
  "recommended_strategy": "aggressive | defensive | balanced",
  "reasoning": "2-4 sentence explanation",
  "specific_advice": "concrete next action or principle",
  "confidence": 0.0-1.0
}"""


CRITIQUE_SYSTEM_PROMPT = """You are a critical Riichi Mahjong reviewer. Your task is to evaluate whether an AI agent's play was good or bad, and explain why.

For each decision point, assess:
- Was the chosen action reasonable given the information available?
- What were the alternatives?
- What would an expert player have done?

Be fair but rigorous. Cite specific tiles, game state, and strategic principles."""


EXPLAINER_SYSTEM_PROMPT = """You are an expert Riichi Mahjong analyst explaining an AI's decision to a human observer.

Your task is to make the AI's reasoning transparent and educational. Explain:
- WHY this action was chosen (strategic reasoning)
- What alternatives were considered and why they were rejected
- What Mahjong principles apply to this situation
- What a human expert would think of this decision

Use clear, educational language. Assume the reader knows basic Mahjong rules but may not be an expert.
Cite specific tiles, game state details, and strategic principles.
Output in English. Use MJAI tile notation (1m-9m, 1p-9p, 1s-9s, E/S/W/N, P/F/C)."""


# ======================================================================
# User prompt templates
# ======================================================================
ANALYZE_GAME_TEMPLATE = """Analyze this completed Mahjong game from the perspective of {player_name}.

## Game Summary
- Final rank: {rank}/4
- Final score: {score}
- Hands played: {num_hands}
- Wins: {wins}, Deal-ins: {deal_ins}
- Riichi declarations: {riichi_count}
- Win rate: {win_rate:.1%}
- Deal-in rate: {deal_in_rate:.1%}

## Key Hands
{key_hands_text}

## Questions to Address
1. What were the agent's main strengths in this game?
2. What were the main weaknesses or mistakes?
3. Were there any critical turning points?
4. What specific advice would improve future play?

Provide a concise analysis (300-500 words)."""


ADVISE_TEMPLATE = """{state_text}

Provide strategic guidance for this decision point.

Remember: output JSON with the structure specified in your system prompt."""


CRITIQUE_DECISION_TEMPLATE = """{state_text}

## Agent's Decision
The agent chose: {chosen_action}

## Alternatives Considered
{alternatives_text}

Critique this decision. Was it good or bad? What would an expert have done?

Output JSON:
{{
  "verdict": "good | acceptable | questionable | bad",
  "reasoning": "2-4 sentence explanation",
  "better_alternative": "what an expert would have done, or null if the chosen action was best",
  "lesson": "one-sentence strategic principle illustrated by this decision"
}}"""


EXPLAIN_DECISION_TEMPLATE = """{state_text}

## AI's Decision
The AI chose: {chosen_action}

## Alternatives Considered
{alternatives_text}

## Your Task
Explain in 150-250 words:
1. Why this action was the best choice given the game state
2. What strategic principles guided this decision
3. Why the alternatives were worse (if any)
4. What a human expert would think of this decision

Be specific, cite tiles and game state details, and use Mahjong terminology correctly."""


# ======================================================================
# Few-shot examples
# ======================================================================
ADVISOR_FEW_SHOT_EXAMPLES = [
    {
        "state": """## Game State
- Round: East round
- Seat: dealer (East)
- Honba: 0, Kyotaku: 0
- Wall remaining: 60/70

## Your Hand (14 tiles)
123m 456p 789s EE P
- Shanten: 0
- Ukeire: 8 tiles

## Dora indicators: 5p

## Riichi: (none)

## Defensive Analysis
- Safe tiles (genbutsu): (none yet)

## Legal actions: discard 1m, discard 2m, ..., discard P, riichi""",
        "response": {
            "situation_assessment": "Dealer in tenpai with a closed hand containing dora (5p) and a pair of winds. Early game with full wall.",
            "key_factors": [
                "Dealer position: winning keeps you dealer, increasing expected value",
                "Tenpai with 8-tile ukeire: strong waiting hand",
                "Dora in hand: base value already elevated",
                "No opponents in riichi: no immediate defensive pressure",
                "Early game: opponents haven't revealed information"
            ],
            "recommended_strategy": "aggressive",
            "reasoning": "As dealer in tenpai with good ukeire and dora, declaring riichi maximizes expected value. The hand has potential for menzen tsumo (2 han) plus the dora, and winning as dealer gives 1.5x the points. No defensive concerns since no one is threatening yet.",
            "specific_advice": "Declare riichi. Discard the safest tile from your hand that doesn't break tenpai — likely P (white dragon) since it's an isolated honor tile that opponents are unlikely to need for a wait.",
            "confidence": 0.92
        }
    },
    {
        "state": """## Game State
- Round: South round
- Seat: North (kamicha)
- Honba: 3, Kyotaku: 2
- Wall remaining: 8/70

## Your Hand (13 tiles)
23m 67p 345s WWW NN
- Shanten: 2
- Ukeire: 4 tiles

## Dora indicators: 5m, 3p

## Riichi: South, West

## Defensive Analysis
- Safe tiles (genbutsu): 6p, 7p
- Dangerous tiles: 2m, 3m, 4m, 5m

## Legal actions: discard 2m, discard 3m, ..., discard N, pass""",
        "response": {
            "situation_assessment": "Late game, two opponents in riichi with high honba. Hand is far from tenpai (shanten 2) with poor ukeire.",
            "key_factors": [
                "Two opponents in riichi: high risk of dealing in",
                "Honba 3 + kyotaku 2: whoever wins gets massive bonus",
                "Wall nearly exhausted (8 tiles): endgame defense critical",
                "Hand is shanten 2 with only 4 ukeire: unlikely to win",
                "You have genbutsu tiles available: can defend safely"
            ],
            "recommended_strategy": "defensive",
            "reasoning": "With two riichi opponents, high honba, and a hand that's unlikely to win, the correct play is to fold completely. The expected value of pushing is negative — you're likely to deal in for a big loss, with small chance of winning yourself. Mawashi (aiming for a safe draw) is the priority.",
            "specific_advice": "Discard genbutsu tiles only (6p or 7p). Do NOT declare riichi. Do NOT push for tenpai. If you run out of safe tiles, discard the tile that's safest based on suji/kabe reasoning — likely an honor tile if you have one.",
            "confidence": 0.95
        }
    }
]


EXPLAINER_FEW_SHOT_EXAMPLES = [
    {
        "state": """## Game State
- Round: East round
- Seat: dealer (East)
- Honba: 0, Kyotaku: 0
- Wall remaining: 55/70

## Your Hand (14 tiles)
123m 456p 789s EE P
- Shanten: 0
- Ukeire: 8 tiles

## Dora indicators: 5p

## Riichi: (none)

## Legal actions: discard 1m, ..., discard P, riichi""",
        "chosen_action": "Declare Riichi",
        "alternatives": """- Discard P (white dragon): probability 35%
- Discard 1m: probability 15%
- Pass: probability 5%""",
        "response": """The AI chose to declare riichi, and this is the correct decision for several reasons.

**Why riichi is optimal:**
The hand is in tenpai (one tile from winning) with excellent characteristics:
1. **Dealer position**: As the dealer (oya), winning this hand pays 1.5x the normal amount. Riichi adds 1 han and opens the possibility of ura-dora and ippatsu, dramatically increasing expected value.
2. **Strong ukeire**: With 8 winning tiles, the hand has a high probability of completing before opponents can defend effectively.
3. **Dora in hand**: The 5p dora is already secured, giving the hand a solid base value even without additional yaku.
4. **No defensive concerns**: No opponents are in riichi yet, and it's early in the game (55 tiles remaining), so the risk of dealing in is low.

**Why alternatives were worse:**
- Discarding P (the most likely alternative at 35%) would keep the hand closed but miss the riichi bonus. Since the hand is already tenpai with good winning tiles, the opportunity cost of not declaring riichi is significant.
- Discarding 1m or passing would either break tenpai or waste a turn — neither is reasonable when you have a winning-ready hand.

**Expert assessment:**
A human expert would make the same decision. Riichi as dealer with a strong tenpai hand and no defensive pressure is textbook aggressive play. The 92% confidence in the AI's recommendation reflects this being a clear-cut case."""
    }
]


# ======================================================================
# Prompt builders
# ======================================================================
def build_advisor_prompt(state_text: str, include_few_shot: bool = True) -> List[Dict[str, str]]:
    """
    Build the messages list for an advisor query.

    Returns a list of message dicts in OpenAI format:
        [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
    """
    messages = [{"role": "system", "content": ADVISOR_SYSTEM_PROMPT}]

    if include_few_shot:
        import json
        for example in ADVISOR_FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": example["state"]})
            messages.append({
                "role": "assistant",
                "content": json.dumps(example["response"], indent=2)
            })

    messages.append({
        "role": "user",
        "content": ADVISE_TEMPLATE.format(state_text=state_text)
    })

    return messages


def build_analyst_prompt(
    player_name: str,
    rank: int,
    score: float,
    num_hands: int,
    wins: int,
    deal_ins: int,
    riichi_count: int,
    win_rate: float,
    deal_in_rate: float,
    key_hands_text: str,
) -> List[Dict[str, str]]:
    """Build messages for a post-game analysis query."""
    return [
        {"role": "system", "content": ANALYST_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": ANALYZE_GAME_TEMPLATE.format(
                player_name=player_name,
                rank=rank,
                score=score,
                num_hands=num_hands,
                wins=wins,
                deal_ins=deal_ins,
                riichi_count=riichi_count,
                win_rate=win_rate,
                deal_in_rate=deal_in_rate,
                key_hands_text=key_hands_text,
            )
        }
    ]


def build_critique_prompt(
    state_text: str,
    chosen_action: str,
    alternatives_text: str,
) -> List[Dict[str, str]]:
    """Build messages for a decision critique query."""
    return [
        {"role": "system", "content": CRITIQUE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": CRITIQUE_DECISION_TEMPLATE.format(
                state_text=state_text,
                chosen_action=chosen_action,
                alternatives_text=alternatives_text,
            )
        }
    ]


def build_explainer_prompt(
    state_text: str,
    chosen_action: str,
    alternatives_text: str,
    include_few_shot: bool = True,
) -> List[Dict[str, str]]:
    """Build messages for a decision explanation query."""
    messages = [{"role": "system", "content": EXPLAINER_SYSTEM_PROMPT}]

    if include_few_shot:
        for example in EXPLAINER_FEW_SHOT_EXAMPLES:
            user_content = (
                f"{example['state']}\n\n"
                f"## AI's Decision\n{example['chosen_action']}\n\n"
                f"## Alternatives Considered\n{example['alternatives']}"
            )
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": example["response"]})

    messages.append({
        "role": "user",
        "content": EXPLAIN_DECISION_TEMPLATE.format(
            state_text=state_text,
            chosen_action=chosen_action,
            alternatives_text=alternatives_text,
        )
    })

    return messages


# ======================================================================
# Standalone test
# ======================================================================
if __name__ == "__main__":
    print("🧪 Testing prompts module...")
    print("=" * 70)

    # Test 1: Advisor prompt
    print("\n[1/4] Advisor prompt")
    messages = build_advisor_prompt("Test state", include_few_shot=True)
    assert len(messages) >= 3  # system + few-shot + user
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    print(f"  ✅ Built {len(messages)} messages")

    # Test 2: Analyst prompt
    print("\n[2/4] Analyst prompt")
    messages = build_analyst_prompt(
        player_name="player_0",
        rank=2,
        score=28000.0,
        num_hands=8,
        wins=2,
        deal_ins=1,
        riichi_count=3,
        win_rate=0.25,
        deal_in_rate=0.125,
        key_hands_text="(no key hands)",
    )
    assert len(messages) == 2
    print(f"  ✅ Built {len(messages)} messages")

    # Test 3: Critique prompt
    print("\n[3/4] Critique prompt")
    messages = build_critique_prompt(
        state_text="Test state",
        chosen_action="Discard 5m",
        alternatives_text="- Discard 6m: 30%",
    )
    assert len(messages) == 2
    print(f"  ✅ Built {len(messages)} messages")

    # Test 4: Explainer prompt
    print("\n[4/4] Explainer prompt")
    messages = build_explainer_prompt(
        state_text="Test state",
        chosen_action="Declare Riichi",
        alternatives_text="- Discard P: 35%",
        include_few_shot=True,
    )
    assert len(messages) >= 3
    print(f"  ✅ Built {len(messages)} messages")

    print("\n" + "=" * 70)
    print("✅ All prompt tests passed!")
    print("=" * 70)