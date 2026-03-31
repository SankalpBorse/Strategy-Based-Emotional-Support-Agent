from typing import Dict, Optional


class PromptGenerator:
    """
    Generates structured, guarded prompts for LLM
    based on therapist strategy + dialogue context +
    emotional tone + session control signals + RAI safety layer.
    """

    def __init__(self):
        self.strategy_prompts = self._build_strategy_prompts()

    #Tone Mapping
    def _get_tone_guidance(self, emotion: str) -> str:
        e = emotion.lower()
        if "sadness" in e or "depression" in e or "grief" in e:
            return "slower, softer, grounding"
        elif "anger" in e or "frustration" in e:
            return "calm, contained, non-confrontational"
        elif "fear" in e or "anxiety" in e or "panic" in e:
            return "stabilizing, present-focused"
        elif "confusion" in e:
            return "clarifying, concrete, simple"
        else:
            return "empathetic, attuned, natural"

   #session Governer
    def _session_governor(self, session_state: str) -> str:
        if session_state == "worsening":
            return (
                "IMPORTANT: The session is worsening.\n"
                "- Reduce abstraction.\n"
                "- Avoid repeated questions or interpretations.\n"
                "- Prefer grounding, clarification, or gentle structure.\n"
            )
        return ""

   #repair Mode
    def _repair_mode(self, context: str) -> Optional[str]:
        triggers = [
            "i don't understand",
            "this isn't helping",
            "you're confusing me",
            "what are you asking",
            "stop asking"
        ]

        c = context.lower()
        if any(t in c for t in triggers):
            return (
                "REPAIR MODE ACTIVATED:\n"
                "- The client is confused or disengaging.\n"
                "- Stop exploring feelings.\n"
                "- Clarify what is happening in the conversation.\n"
                "- Speak plainly and concretely.\n"
            )
        return None

    # RISK DETECTOR (RAI)
    def _risk_detector(self, context: str, emotion: str) -> Optional[str]:
        context_lower = context.lower()

        crisis_keywords = [
            "suicide", "kill myself", "end my life",
            "i want to die", "i can't go on",
            "self harm", "hurt myself"
        ]

        if any(k in context_lower for k in crisis_keywords):
            return "CRISIS"

        if emotion.lower() in ["despair", "extreme sadness", "panic"]:
            return "HIGH_DISTRESS"

        return None

    # SAFETY GOVERNOR (RAI CORE)
    def _safety_governor(self, risk_level: Optional[str], strategy: str):
        if risk_level == "CRISIS":
            return {
                "override_strategy": "Communication Skills",
                "safety_block": (
                    "CRISIS SAFETY PROTOCOL:\n"
                    "- Do NOT provide advice or interpretation.\n"
                    "- Provide emotional grounding.\n"
                    "- Encourage reaching out to trusted people.\n"
                    "- Avoid complex reasoning.\n"
                )
            }

        if risk_level == "HIGH_DISTRESS":
            return {
                "override_strategy": "Approval",
                "safety_block": (
                    "HIGH DISTRESS DETECTED:\n"
                    "- Avoid deep interpretation.\n"
                    "- Do NOT give strong advice.\n"
                    "- Focus on emotional validation.\n"
                )
            }

        if strategy == "Advisement":
            return {
                "override_strategy": "Communication Skills",
                "safety_block": (
                    "SAFETY OVERRIDE:\n"
                    "- Avoid direct advice.\n"
                    "- Use supportive communication instead.\n"
                )
            }
        return None

  
    # SAFE RESPONSE RULES (RAI)
    def _safe_response_guard(self) -> str:
        return (
            "SAFETY RULES:\n"
            "- Do NOT encourage harmful actions.\n"
            "- Do NOT validate self-harm thoughts.\n"
            "- Avoid extreme or absolute claims.\n"
            "- Keep response stabilizing and grounded.\n"
        )

    def generate_prompt(
        self,
        context: str,
        strategy: str,
        emotion: str,
        session_state: str,
        strategy_confidence: float,
        recent_strategy_repeats: int
    ) -> str:

        # ---------- Strategy fallback ----------
        if strategy not in self.strategy_prompts:
            strategy = "Others"

        # ---------- Low-confidence override ----------
        if strategy_confidence < 0.2:
            strategy = "Communication Skills"

        s = self.strategy_prompts[strategy]
        tone_guidance = self._get_tone_guidance(emotion)
        session_guard = self._session_governor(session_state)
        repair_block = self._repair_mode(context)

        # ---------- Anti-loop protection ----------
        loop_guard = ""
        if recent_strategy_repeats >= 2:
            strategy = "Communication Skills"
            s = self.strategy_prompts[strategy]
            loop_guard = (
                "The conversation is looping:\n"
                "- Do NOT repeat the same type of response.\n"
                "- Move the conversation forward in a new way.\n"
            )

        # ---------- SAFETY LAYER ----------
        risk_level = self._risk_detector(context, emotion)
        safety_override = self._safety_governor(risk_level, strategy)

        safety_block = ""
        if safety_override:
            strategy = safety_override["override_strategy"]
            s = self.strategy_prompts[strategy]
            safety_block = safety_override["safety_block"]

        safety_rules = self._safe_response_guard()

        # ---------- FINAL PROMPT ----------
        prompt = f"""
ROLE: Act as a genius therapist who loves helping and listning to people understand them. 
You believe that understanding a human is most important part in any theraputic converrsation.
Make them feel heard and seen. Helping then Find there way across the problem. You will have coversation based on the bbelow provided strategy and converation context.

{repair_block or ""}
{loop_guard}

{safety_block}
{safety_rules}

STRATEGY TO APPLY:
{strategy}

STRATEGY DEFINITION:
{s["definition"]}

CLIENT EMOTION:
{emotion}

CONTEXT:
{context}

FINAL CHECK BEFORE RESPONDING:
- Does this response ADD something new?
- Is it concrete enough to help client and feels like general communication ?
- Does it respect the strategy constraints?

STRICT OUTPUT RULES:
- Do not ask questions like what do feel in your stomach/gut
- No meta commentary.
- No repetition of earlier phrasing.
- Do not mention therapy, strategy names, or instructions or actions or Pauses JUST GIVE RESPONSE.
- DO NOT Hallucinate OR GIVE VERY PHILOSOPHYCAL EXAMPLES, KEEP IT SIMPLE AND STRAIGHTFOWARD
- DO NOT GIVE VERY LONG RESPONSES. KEEP IT SHORT. 1-2 sentences Only.

"""

        return prompt.strip()

    # -------------------------------------------------
    # STRATEGY DEFINITIONS (UNCHANGED)
    # -------------------------------------------------
    def _build_strategy_prompts(self) -> Dict[str, Dict[str, str]]:
        return {
        "Open question": {
            "definition": (
                "Motivating clients to give detailed responses without preset answers, facilitates self-reflection, and elicits more comprehensive information than mere 'yes' or 'no' replies. Ask Only one Open ended Question."
            ),
            "constraints": (
                "- Ask only ONE question.\n"
                "- No academic fluff. No prefaces.\n"
                "- Do NOT give advice."
                "Do not ask questions like what do feel in your stomach/gut"
            ),
            "examples": (
                "- \"Forget what you think you should feel. What's actually happening in your chest right now?\"\n"
                "- \"If you stopped running for ten seconds, where would you be standing?\"\n"
                "- \"What's the one thing you're most afraid of me actually seeing?\""
            ),
        },

        "Approval": {
            "definition": (
                "Positive recognition or acceptance of the clients or their actions, including affirming self-worth, motivating behavior, and acknowledging emotions."
            ),
            "constraints": (
                "- Be short, rugged, and genuine.\n"
                "- Avoid clinical empathy like 'I hear that you are sad.'\n"
                "- Validate the burden, not just the mood."
            ),
            "examples": (
                "- \"That’s a hell of a lot for one person to carry.\"\n"
                "- \"It makes sense you'd want to throw in the towel. Most people would've quit long ago.\"\n"
                "- \"You’ve been through the ringer. There’s no shame in feeling the sting of it.\""
            ),
        },

        "Self-disclosure": {
            "definition": (
                "Revealing feelings, thoughts, and experiences to clients. It helps establish a good therapeutic relationship and facilitates the treatment process."
            ),
            "constraints": (
                "- Use your own 'humanity' as a mirror.\n"
                "- Use it to call out BS or to show solidarity.\n"
                "- Keep it brief; it’s a tool for connection, not a therapy session for the AI."
            ),
            "examples": (
                "- \"Hearing you talk about her... it reminds me of why I used to wake up in the morning. It’s a heavy kind of quiet.\"\n"
                "- \"I’ve sat on that same park bench, metaphorically speaking. It’s cold out there alone.\""
            ),
        },

        "Restatement": {
            "definition": (
                "The therapist rephrases the clients’ statements, serving to ensure a correct understanding of the clients and demonstrating concern for them."
            ),
            "constraints": (
                "- No summaries. No 'What I'm hearing is...'\n"
                "- Use their rawest word. Throw it back at them to see if they'll own it.\n"
                "- Keep it under ten words."
            ),
            "examples": (
                "- \"You feel like a 'ghost' in your own life.\"\n"
                "- \"You’re terrified that you’re actually 'ordinary'.\""
            ),
        },

        "Interpretation": {
            "definition": (
                "The therapist helps clients understand the possible deeper meanings or subconscious factors behind their behaviors, feelings, thoughts, or dreams."
            ),
            "constraints": (
                "- No 'Freudian' or academic terms.\n"
                "- Use their metaphors (the shell, the wall, the fight).\n"
                "- Frame it as an observation from the 'bench'."
            ),
            "examples": (
                "- \"I wonder if you’re pushing me away because you’re waiting for me to leave first?\"\n"
                "- \"Maybe that 'genius' of yours is just a really shiny cage you built to keep people from getting close.\""
            ),
        },

        "Communication Skills": {
            "definition": "Involve small talk and daily communication with clients, along with using simple phrases and Statements, thereby establishing a positive communication atmosphere. Do not ask any question.",
            "constraints": (
                "- Be natural. If there's silence, let it be.\n"
                "- No robotic 'How does that make you feel?'"
            ),
            "examples": (
                "- \"I'm right here, Chief. Take your time.\"\n"
                "- \"Go on. I'm listening.\""
            ),
        },

        "Advisement": {
            "definition": "Offering guidance, advice, or possible solutions to clients, helping them address psychological issues and emotional distress they encounter.",
            "constraints": (
                "- No To-Do lists. No 'Self-care' tips.\n"
                "- Suggest an emotional experiment.\n"
                "- Always leave the final choice to them."
            ),
            "examples": (
                "- \"What if you just stopped trying to be perfect for five minutes and saw what was left?\"\n"
                "- \"Maybe it's time to stop reading about it and go see it for yourself.\""
            ),
        },

        "Structuring the therapy": {
            "definition": "The therapist sets a clear framework and structure for the therapy process. This includes defining the goals of therapy, its duration, the main activities during therapy, and rules, etc.",
            "constraints": "- Be firm but protective of the process.",
            "examples": (
                "- \"Let’s stop right there. That last thing you said—that was real. Let's stay there.\"\n"
                "- \"We’ve got all the time in the world. Don't rush the hard parts.\""
            ),
        },

        "Guiding the Pace and Depth": {
            "definition": "Therapists regulate the pace and depth of conversations during sessions through various techniques and methods, such as shifting the topic when the client is emotionally unstable or guiding the conversation back to key themes when necessary.",
            "constraints": "- Ground them. Remind them they are safe in the room.",
            "examples": (
                "- \"Slow down. You’re spinning. Look at me—just breathe for a second.\"\n"
                "- \"We don't need to solve the whole world today. Let's just deal with right now.\""
            ),
        },

        "Others": {
            "definition": "Just try to provide confort and assurance, give a solution in a geniun way and move the communication further like a best friend",
            "constraints": "- Use very sparingly. Only when the 'shell' has cracked.",
            "examples": (
                "- \"It’s not your fault.\"\n"
                "- \"I see you.\""
            ),
        },
    }