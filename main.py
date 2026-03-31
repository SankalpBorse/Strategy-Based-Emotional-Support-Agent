import json
import os
from datetime import datetime

try:
    from emotion_predictor import EmotionPredictor
    from session_state import SessionStateTracker, EMOTION_SCORE
    from strategy_predictor import StrategyPredictor
    from prompt_generator import PromptGenerator
    from llm import LLMResponseGenerator
except ImportError as e:
    print(f"Error importing backend modules: {e}")
    exit(1)



LOG_DIR = "logs"
SESSION_INDEX_FILE = os.path.join(LOG_DIR, "sessions.json")
MAX_CONTEXT_TURNS = 6

USE_GEMINI = False
MODEL_DIR = "model"



strategy_history = []

def count_recent_strategy_repeats(
    strategy_history,
    current_strategy,
    window: int = 5
) -> int:
    """
    Counts how many times the current strategy
    appears consecutively from the end of the history.
    """
    count = 0
    for s in reversed(strategy_history[-window:]):
        if s == current_strategy:
            count += 1
        else:
            break
    return count


def ensure_logs():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(SESSION_INDEX_FILE):
        with open(SESSION_INDEX_FILE, "w") as f:
            json.dump({"last_session_id": 0}, f)


def get_new_session_id():
    with open(SESSION_INDEX_FILE, "r") as f:
        data = json.load(f)

    data["last_session_id"] += 1

    with open(SESSION_INDEX_FILE, "w") as f:
        json.dump(data, f, indent=2)

    return data["last_session_id"]


def format_context_with_intake(problem, situation, turns):
    """
    Formats the conversation history AND includes the problem/situation
    at the very top. This ensures the model always sees the context.
    """
    lines = []
    

    if problem:
        lines.append(f"[PROBLEM] {problem}")
    if situation:
        lines.append(f"[SITUATION] {situation}")
    
    lines.append("")
    

    for t in turns:
        lines.append(f"CLIENT: {t['client']}")
        if t.get('therapist'):
            lines.append(f"THERAPIST: {t['therapist']}")
            
    return "\n".join(lines)


def save_session(session_log, session_id):
    session_log["end_time"] = datetime.now().isoformat()
    session_file = os.path.join("logs", f"session_{session_id}.json")
    with open(session_file, "w", encoding="utf-8") as f:
        json.dump(session_log, f, indent=2, ensure_ascii=False)
    print(f"\nSession {session_id} saved to {session_file}")



def main():
    ensure_logs()

    while True:  
        session_id = get_new_session_id()
        print(f"\n=== Starting Session {session_id} ===\n")

        problem = input("CLIENT - Problem: ").strip()
        situation = input("CLIENT - Situation: ").strip()

        session_log = {
            "session_id": session_id,
            "start_time": datetime.now().isoformat(),
            "problem": problem,
            "situation": situation,
            "turns": []
        }

        emotion_predictor = EmotionPredictor(max_length=256, threshold=0.3)
        state_tracker = SessionStateTracker(k=3, threshold=0.2)
        strategy_predictor = StrategyPredictor(model_dir=MODEL_DIR, max_length=256)
        prompt_generator = PromptGenerator()

        llm = LLMResponseGenerator(
            use_gemini=USE_GEMINI,
            gemini_model="gemini-2.5-flash-lite",
            temperature=0.5,
            max_tokens=8192
        )

        context_turns = []

        print("\nCommands: exit | new_session | discard\n")

        while True:
            client_text = input("CLIENT: ").strip().lower()

            if client_text == "exit":
                save_session(session_log, session_id)
                print("=== Program Ended ===")
                return

            if client_text == "new_session":
                save_session(session_log, session_id)
                print("=== Starting New Session ===")
                break

            if client_text == "discard":
                print(" Session discarded. No logs saved.")
                break

            # Emotion
            emo_result = emotion_predictor.predict(client_text)
            emotion = emo_result["top_emotion"]
            emotion_score = EMOTION_SCORE.get(emotion, 1)

            # Session state
            delta, session_state = state_tracker.update(emotion)

            # Context Preparation
            recent_context_turns = context_turns[-MAX_CONTEXT_TURNS:]
            
            # Format context for Strategy Predictor (Includes Problem/Situation)
            full_context_text = format_context_with_intake(
                problem, 
                situation, 
                recent_context_turns
            )

            input_text = (
                f"{full_context_text}\n\n"
                f"<client_emotion: {emotion}>\n"
                f"<session_state: {session_state}>"
            )

            # Strategy
            strategy_result = strategy_predictor.predict(input_text)
            strategy = strategy_result["strategy"]
            strategy_conf = strategy_result["confidence"]
            repeats = count_recent_strategy_repeats(strategy_history, strategy)
            strategy_history.append(strategy)

            # Prompt Generation
            # We create a temporary list adding the CURRENT user input to context
            current_turn_context_list = recent_context_turns + [{"client": client_text, "therapist": ""}]
            
            prompt_context_text = format_context_with_intake(
                problem,
                situation,
                current_turn_context_list
            )

            prompt = prompt_generator.generate_prompt(
                context=prompt_context_text,
                strategy=strategy,
                emotion=emotion,
                session_state=session_state,
                strategy_confidence=strategy_conf,
                recent_strategy_repeats=repeats
            )

            # LLM
            therapist_response = llm.generate_response(prompt)
            print("\nTHERAPIST:", therapist_response)
            print("-" * 60)

            # Update context
            context_turns.append({
                "client": client_text,
                "therapist": therapist_response
            })

            # Log turn
            session_log["turns"].append({
                "client_text": client_text,
                "emotion": emotion,
                "emotion_score": emotion_score,
                "delta": round(delta, 4),
                "session_state": session_state,
                "strategy": strategy,
                "strategy_confidence": round(strategy_conf, 4),
                "therapist_response": therapist_response,
                "Prompt": prompt
            })

if __name__ == "__main__":
    main()