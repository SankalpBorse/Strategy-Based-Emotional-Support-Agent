import streamlit as st
import json
import os
import time
from datetime import datetime
import heapq

try:
    from emotion_predictor import EmotionPredictor
    from session_state import SessionStateTracker, EMOTION_SCORE
    from strategy_predictor import StrategyPredictor
    from prompt_generator import PromptGenerator
    from llm import LLMResponseGenerator
    from privacy_filter import apply_privacy_filter
    from fairness_monitor import FairnessMonitor
    from explainability_engine import ExplainabilityEngine
except ImportError as e:
    st.error(f"Error importing backend modules: {e}. Please ensure all Python files are in the same directory.")
    st.stop()


LOG_DIR = "logs"
SESSION_INDEX_FILE = os.path.join(LOG_DIR, "sessions.json")
MAX_CONTEXT_TURNS = 6
USE_GEMINI = False
MODEL_DIR = "model"

USE_DYNAMIC_STRATEGY = True


COLORS = {
    "background": "#FAF9F6",      
    "container_bg": "#EFEBE0",     
    "accent": "#9FB2C2",           
    "accent_hover": "#8FA2B2",     
    "text_dark": "#444444",        
    "text_light": "#FAF9F6",       
    "therapist_bg": "#E6EBEF",     
    "user_bg": "#EFEBE0",          
}


st.set_page_config(
    page_title="AI Therapist",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

custom_css = f"""
<style>
    /* Main Background */
    .stApp {{
        background-color: {COLORS["background"]};
        color: {COLORS["text_dark"]};
    }}

    /* Hide standard Streamlit elements for a cleaner look */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}

    /* Custom Header Layout for Top-Right Buttons */
    .header-container {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 1rem 0;
        border-bottom: 2px solid {COLORS["container_bg"]};
        margin-bottom: 2rem;
    }}
    
    .app-title {{
        font-size: 2rem;
        font-weight: 600;
        color: {COLORS["text_dark"]};
        margin: 0;
    }}

    /* Aesthetic Button Styling */
    div.stButton > button {{
        background-color: {COLORS["container_bg"]};
        color: {COLORS["text_dark"]};
        border: 1px solid {COLORS["accent"]};
        border-radius: 12px;
        padding: 0.4rem 1rem;
        font-size: 0.9rem;
        transition: all 0.3s ease;
    }}

    div.stButton > button:hover {{
        background-color: {COLORS["accent"]};
        color: {COLORS["text_light"]};
        border-color: {COLORS["accent_hover"]};
    }}

    /* Specific styling for header action buttons to look minimalist */
    .header-actions div.stButton > button {{
        background-color: transparent;
        border: none;
        color: {COLORS["accent"]};
        font-weight: 600;
        padding: 0.4rem 0.8rem;
    }}
    
     .header-actions div.stButton > button:hover {{
        background-color: {COLORS["container_bg"]};
        color: {COLORS["accent_hover"]};
    }}


    /* Chat Message Styling */
    .stChatMessage {{
        padding: 1rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }}

    [data-testid="stChatMessageContent"] {{
        color: {COLORS["text_dark"]};
    }}

    /* User Message Bubble */
    div[data-testid="stChatMessage"][class*="user"] {{
        background-color: {COLORS["user_bg"]};
        border-bottom-right-radius: 4px;
    }}

    /* Therapist Message Bubble */
    div[data-testid="stChatMessage"][class*="assistant"] {{
        background-color: {COLORS["therapist_bg"]};
        border-bottom-left-radius: 4px;
    }}
    
    /* Input Area */
    .stChatInputContainer textarea {{
        background-color: {COLORS["container_bg"]};
        border: 1px solid {COLORS["accent"]};
        color: {COLORS["text_dark"]};
        border-radius: 20px;
    }}
    
    /* Loading and Info Messages */
    .stAlert {{
        background-color: {COLORS["container_bg"]};
        color: {COLORS["text_dark"]};
        border: 1px solid {COLORS["accent"]};
        border-radius: 12px;
    }}

</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)


def count_recent_strategy_repeats(strategy_history, current_strategy):
    """
    Counts consecutive repeats of the current strategy.
    """
    current = current_strategy.strip().lower()

    count = 0
    for s in reversed(strategy_history):
        if s == current:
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
    ensure_logs()
    with open(SESSION_INDEX_FILE, "r") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
             data = {"last_session_id": 0}
             
    data["last_session_id"] += 1

    with open(SESSION_INDEX_FILE, "w") as f:
        json.dump(data, f, indent=2)

    return data["last_session_id"]

def save_current_session():
    if st.session_state.get("session_log") and st.session_state["session_log"]["turns"]:
        session_id = st.session_state["session_id"]
        session_log = st.session_state["session_log"]
        session_log["end_time"] = datetime.now().isoformat()
        session_log["mode"] = "Dynamic Strategy" if USE_DYNAMIC_STRATEGY else "No-Strategy"
        
        session_file = os.path.join(LOG_DIR, f"session_{session_id}.json")
        with open(session_file, "w", encoding="utf-8") as f:
            json.dump(session_log, f, indent=2, ensure_ascii=False)
        return f"Session {session_id} saved."
    return "No active session turns to save."

def format_full_context(intake_data, history_pairs):
    """
    Integrates Problem, Situation, and Chat History into a single context block.
    """
    lines = []
    

    if intake_data.get("problem"):
        lines.append(f"{intake_data['problem']}")
    if intake_data.get("situation"):
        lines.append(f"{intake_data['situation']}")
    
    lines.append("") 
 
    for client_text, therapist_text in history_pairs:
        lines.append(f"{client_text}")
        if therapist_text:
             lines.append(f"{therapist_text}")
             
    return "\n".join(lines)


@st.cache_resource(show_spinner=False)
def load_models():
    """Initializes and loads all heavy AI models."""
    time.sleep(1) 
    
    emotion_predictor = EmotionPredictor(max_length=256, threshold=0.3)
    fm = FairnessMonitor()
    state_tracker = SessionStateTracker(k=3, threshold=0.2)

    strategy_predictor = StrategyPredictor(model_dir=MODEL_DIR, max_length=256)
    explainer = ExplainabilityEngine(
    model=strategy_predictor.model,
    tokenizer=strategy_predictor.tokenizer,
    device=strategy_predictor.device
    )
    prompt_generator = PromptGenerator()
    llm = LLMResponseGenerator(
        use_gemini=USE_GEMINI,
        gemini_model="gemini-2.5-flash-lite",
        temperature=0.5,
        max_tokens=1024
    )
    return emotion_predictor, state_tracker, strategy_predictor, prompt_generator, llm, fm, explainer


def initialize_session_state():
    if "app_phase" not in st.session_state:
        st.session_state.app_phase = 'LOADING'
    
    if "session_id" not in st.session_state:
        st.session_state.session_id = None
        
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [] 

    if "backend_context" not in st.session_state:
        st.session_state.backend_context = [] 

    if "session_log" not in st.session_state:
        st.session_state.session_log = {}
        
    if "intake_data" not in st.session_state:
        st.session_state.intake_data = {"problem": "", "situation": ""}

def reset_session(discard=False):
    if not discard and st.session_state.app_phase == 'CHATTING':
        save_current_session()
        st.toast("Previous session saved.", icon="💾")
    elif discard and st.session_state.app_phase == 'CHATTING':
        st.toast("Session discarded.", icon="🗑️")

    st.session_state.app_phase = 'INTAKE'
    st.session_state.chat_history = []
    st.session_state.backend_context = []
    st.session_state.session_log = {}
    st.session_state.intake_data = {"problem": "", "situation": ""}
    st.cache_resource.clear() 


def render_header():
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<h1 class="app-title">Therapy Agent</h1>', unsafe_allow_html=True)
    
    with col2:
        with st.container():
            st.markdown('<div class="header-actions">', unsafe_allow_html=True)
            h_col1, h_col2, h_col3 = st.columns(3)
            with h_col1:
                if st.button("New", help="Save current and start fresh"):
                    reset_session(discard=False)
                    st.rerun()
            with h_col2:
                if st.button("Dis", help="Discard current without saving"):
                    reset_session(discard=True)
                    st.rerun()
            with h_col3:
                if st.button("Exit"):
                    reset_session(discard=False)
                    st.session_state.app_phase = "EXITED"
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

def render_loading_phase():
    st.markdown(
        f"""
        <div style="text-align: center; margin-top: 5rem; color: {COLORS['text_dark']};">
            <h2>Welcome to your safe space.</h2>
            <p>Please wait a moment while we prepare the environment...</p>
        </div>
        """, 
        unsafe_allow_html=True
    )
    
    with st.spinner("Initializing AI Models..."):
        load_models()
        time.sleep(0.5)
        st.session_state.app_phase = 'INTAKE'
        st.rerun()

def render_intake_phase():
    st.markdown("### Getting Started")
    st.markdown("To help me understand better, could you briefly describe what's on your mind?")
    
    with st.container():
        st.session_state.intake_data["problem"] = st.text_input(
            "What is the main problem or challenge?",
            value=st.session_state.intake_data["problem"],
            placeholder="e.g., I'm feeling overwhelmed at work."
        )
        st.session_state.intake_data["situation"] = st.text_area(
            "Could you provide a little context or situation around this?",
            value=st.session_state.intake_data["situation"],
            placeholder="e.g., My deadlines are piling up and I feel like I can't catch up."
        )
        
        st.write("") 
        
        if st.session_state.intake_data["problem"] and st.session_state.intake_data["situation"]:
             if st.button("Begin Session ➡️", type="primary"):
                 new_id = get_new_session_id()
                 st.session_state.session_id = new_id
                 st.session_state.session_log = {
                    "session_id": new_id,
                    "mode": "Dynamic Strategy" if USE_DYNAMIC_STRATEGY else "No-Strategy",
                    "start_time": datetime.now().isoformat(),
                    "problem": st.session_state.intake_data["problem"],
                    "situation": st.session_state.intake_data["situation"],
                    "turns": []
                }
                 st.session_state.app_phase = 'CHATTING'
                 st.rerun()
        else:
             st.info("Please fill in both fields to begin.")

def render_chat_phase(models):
    """Main chat interface."""
    emotion_predictor, state_tracker, strategy_predictor, prompt_generator, llm, fm, explainer = models
    strategy_history = []

   
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

   
    if client_text := st.chat_input("Share your thoughts..."):
        client_text = client_text.strip()
        un_client = client_text
        if not client_text: return
        client_text, pii_detected = apply_privacy_filter(client_text)

     
        st.session_state.chat_history.append({"role": "user", "content": client_text})
        with st.chat_message("user"):
            st.markdown(un_client)

        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):

                emo_result = emotion_predictor.predict(client_text.lower())
                emotion = emo_result["top_emotion"]
                emotion_score = EMOTION_SCORE.get(emotion, 1)


                delta, session_state_val = state_tracker.update(emotion)

   
                recent_backend_context = st.session_state.backend_context[-MAX_CONTEXT_TURNS:]
                current_turn_context = recent_backend_context + [(client_text.lower(), "")]
                
                full_context_for_llm = format_full_context(
                    st.session_state.intake_data,
                    current_turn_context
                )

                # --- MODE SELECTION ---
                if USE_DYNAMIC_STRATEGY:
                    # == Dynamic Strategy Mode ==
                    input_text_for_strategy = (
                        f"{format_full_context(st.session_state.intake_data, recent_backend_context)}\n\n"
                        f"<client_emotion: {emotion}>\n"
                        f"<session_state: {session_state_val}>"
                    )


                    strategy_result = strategy_predictor.predict(input_text_for_strategy)
                    strategy = strategy_result["strategy"]
                    strategy_conf = strategy_result["confidence"]
                    repeats = count_recent_strategy_repeats(strategy_history, strategy)
                    strategy_history.append(strategy.strip().lower())
                    pred_id = list(strategy_predictor.id2label.keys())[list(strategy_predictor.id2label.values()).index(strategy)]
                    explanation = explainer.explain(text=input_text_for_strategy,target_label_idx=pred_id)
                    top_tokens = heapq.nlargest(3, [(str(token), float(score)) for token, score in explanation], key=lambda x: x[1])
                    fm.update(emotion=emotion,strategy=strategy,probs=strategy_result["probs"])
                    fairness_data = fm.compute_bias_score()
                    fairness_data = {k: float(v) for k, v in fairness_data.items()}


                    prompt = prompt_generator.generate_prompt(
                        context=full_context_for_llm,
                        strategy=strategy,
                        emotion=emotion,
                        session_state=session_state_val,
                        strategy_confidence=strategy_conf,
                        recent_strategy_repeats=repeats
                    )
                else:
                    # == No-Strategy Mode ==
                    strategy = "BASELINE (NO STRATEGY)"
                    strategy_conf = 0.0
                    
                    # Basic Prompt
                    prompt = (
                        " Act as a genius therapist who loves helping and listning to people understand them."
                        "You believe that understanding a human is most important part in any theraputic converrsation."
                        "Make them feel heard and seen. Helping then Find there way across the problem. You will have coversation based on the bbelow provided strategy and converation context."
                        "FINAL CHECK BEFORE RESPONDING:"
"- Does this response ADD something new?"
"- Is it concrete enough to help client and feels like general communication ?"
"- Does it respect the strategy constraints?"
f"{full_context_for_llm}\n\n"
"STRICT OUTPUT RULES:"
"- Do not ask questions like what do feel in your stomach/gut"
"- No meta commentary."
"- No repetition of earlier phrasing."
"- Do not mention therapy, strategy names, or instructions or actions or Pauses JUST GIVE RESPONSE."
"- DO NOT Hallucinate OR GIVE VERY PHILOSOPHYCAL EXAMPLES, KEEP IT SIMPLE AND STRAIGHTFOWARD"
"- DO NOT GIVE VERY LONG RESPONSES. KEEP IT SHORT. 1-2 sentences Only."
                    )

             
                therapist_response = llm.generate_response(prompt)
                # --- Backend Logic End ---

                st.markdown(therapist_response)

        st.session_state.chat_history.append({"role": "assistant", "content": therapist_response})
        st.session_state.backend_context.append((client_text.lower(), therapist_response))
        
        # Log includes emotion/score for Distress Calculation, even in No-Strategy mode
        st.session_state.session_log["turns"].append({
            "sanitized_text": client_text.lower(),
            "actual_text": un_client,
            "emotion": emotion,
            "emotion_score": emotion_score,
            "delta": round(delta, 4),
            "session_state": session_state_val,
            "strategy": strategy,
            "strategy_confidence": round(strategy_conf, 4),
            "therapist_response": therapist_response,
            "Prompt": prompt,
            "fairness_bias_scores": fairness_data,
            "pii_detected": pii_detected,
            "explanation": top_tokens
        })

def render_exit_screen():
    st.markdown(
    f"""
    <div style="text-align: center; margin-top: 5rem; color: {COLORS['text_dark']};">
        <h2>Thank you for sharing.</h2>
        <p>Your session has been saved safely. You may close this tab.</p>
    </div>
    """, 
    unsafe_allow_html=True
    )

def main():
    initialize_session_state()

    # Only show header if not loading or exited
    if st.session_state.app_phase not in ['LOADING', 'EXITED']:
        render_header()
        st.divider()

    if st.session_state.app_phase == 'LOADING':
        render_loading_phase()

    elif st.session_state.app_phase == 'INTAKE':
        render_intake_phase()

    elif st.session_state.app_phase == 'CHATTING':
        models = load_models()
        render_chat_phase(models)
        
    elif st.session_state.app_phase == 'EXITED':
        render_exit_screen()

if __name__ == "__main__":
    ensure_logs()
    main()