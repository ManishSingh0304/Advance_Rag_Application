import os
import time
import uuid
import requests
import logfire
import streamlit as st

def _get_secret(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key)
        if val:
            return str(val)
    except Exception:
        pass
    return os.getenv(key, default)


# Initialize Logfire safely for Streamlit Cloud
try:
    token = _get_secret("LOGFIRE_TOKEN") or None
    logfire.configure(token=token, send_to_logfire="if-token-present")
    LOGFIRE_STATUS = "Connected" if token else "Local (No Token)"
except Exception:
    LOGFIRE_STATUS = "Standby"

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CUSTOM STYLING ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1050px; }
    .hero-card {
        background: linear-gradient(135deg, rgba(59,130,246,0.12), rgba(139,92,246,0.12));
        border: 1px solid rgba(148,163,184,0.25);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0 0 0.35rem 0; }
    .hero-sub { font-size: 0.95rem; opacity: 0.85; margin: 0; }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.45rem; margin-top: 0.75rem; }
    .pill {
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        background: rgba(99,102,241,0.14);
        border: 1px solid rgba(99,102,241,0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

AI_AVATAR = "🤖"
USER_AVATAR = "👤"

SAMPLE_PROMPTS = [
    "How does Kubernetes Horizontal Pod Autoscaling work?",
    "Explain Kubernetes CronJobs and Job Management",
    "How do parallel work queues work in Kubernetes?",
    "What topics can you help me with?",
]

# --- SESSION STATE ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
    logfire.info(f"✨ New User Session Created: {st.session_state.session_id}")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


def _check_backend(url: str, timeout: int = 15) -> tuple[bool, str]:
    try:
        r = requests.get(f"{url}/", timeout=timeout)
        if r.status_code == 200:
            return True, "Online"
        return False, f"HTTP {r.status_code}"
    except Exception as e:
        return False, type(e).__name__


def _render_assistant_meta(msg: dict) -> None:
    steps = msg.get("thought_process") or []
    sources = msg.get("sources") or []
    latency = msg.get("latency")
    status_text = msg.get("status", "")

    badges = []
    if "Blocked" in status_text:
        badges.append("🛡️ Guardrails Gate")
    elif any("Cache: Hit" in s for s in steps):
        badges.append("⚡ Gateway Cache Hit")
    elif sources:
        badges.append(f"📚 {len(sources)} Grounded Chunks")
    else:
        badges.append("💬 Conversational Memory")

    if latency is not None:
        badges.append(f"⏱️ {latency:.2f}s")

    if badges:
        st.caption(" · ".join(badges))

    if steps:
        with st.expander("🧭 Agent Reasoning Trace", expanded=False):
            for step in steps:
                st.markdown(f"- `{step}`")

    if sources:
        with st.expander(f"📄 Retrieved Context ({len(sources)} chunks)", expanded=False):
            for i, source in enumerate(sources, start=1):
                clean = source.replace("CONTENT:", "", 1).strip()
                preview = clean[:95].replace("\n", " ") + ("..." if len(clean) > 95 else "")
                st.markdown(f"**Chunk {i}** — _{preview}_")
                st.info(clean)


# --- SIDEBAR ---
base_url = _get_secret("BACKEND_URL", "http://localhost:8000").rstrip("/")
with st.sidebar:
    st.title("🧠 Agent OS")
    is_online, status_detail = _check_backend(base_url)

    if is_online:
        st.success("🟢 Backend Online")
    else:
        st.warning(f"🟡 Backend Sleeping / Unreachable ({status_detail})")
        if st.button("🔄 Wake / Retry Backend", use_container_width=True):
            with st.spinner("Waking Render backend (up to 60s)..."):
                _check_backend(base_url, timeout=60)
            st.rerun()

    if "localhost" in base_url or "127.0.0.1" in base_url:
        st.error("⚠️ `BACKEND_URL` is not set in Streamlit Secrets — still pointing to localhost.")
    else:
        st.caption(f"API: `{base_url}`")

    st.info(f"Thread ID: `{st.session_state.session_id[:8]}`")
    st.caption(f"Logfire: {LOGFIRE_STATUS}")

    st.markdown("---")
    if st.button("🗑️ New Chat & Clear Memory", use_container_width=True, type="primary"):
        logfire.warning(f"🗑️ Memory Wipe Triggered for session: {st.session_state.session_id}")
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.pending_prompt = None
        st.rerun()

    st.markdown("---")
    st.caption("**Pipeline**: NeMo Guardrails → LangGraph Planner → Qdrant/Local + FlashRank → Groq")

# --- HERO HEADER ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🤖 Enterprise Agentic Assistant</div>
        <p class="hero-sub">
            Ask technical questions about Kubernetes, Intel hardware, or enterprise networking — backed by semantic retrieval, reranking, and safety guardrails.
        </p>
        <div class="pill-row">
            <span class="pill">🛡️ NeMo Guardrails</span>
            <span class="pill">🧠 LangGraph Memory</span>
            <span class="pill">⚡ FlashRank Reranker</span>
            <span class="pill">🔎 Qdrant + Local Fallback</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- EMPTY STATE SUGGESTIONS ---
if not st.session_state.messages:
    st.markdown("**Try a quick question:**")
    cols = st.columns(2)
    for idx, sample in enumerate(SAMPLE_PROMPTS):
        if cols[idx % 2].button(sample, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_prompt = sample
            st.rerun()

# --- CHAT HISTORY ---
for message in st.session_state.messages:
    avatar = AI_AVATAR if message["role"] == "assistant" else USER_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _render_assistant_meta(message)

# --- INPUT HANDLING ---
user_input = st.chat_input("Ask about Kubernetes, Intel hardware, or networking...")
prompt = user_input or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt:
    with logfire.span("💬 User Chat Interaction", user_query=prompt, session_id=st.session_state.session_id):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar=AI_AVATAR):
            t0 = time.perf_counter()
            with st.status("🔍 Running Agentic RAG pipeline...", expanded=True) as status_box:
                try:
                    with logfire.span("📡 Calling RAG Backend"):
                        resp = requests.post(
                            f"{base_url}/query",
                            json={"q": prompt, "thread_id": st.session_state.session_id},
                            timeout=120,
                        )
                        resp.raise_for_status()
                        data = resp.json()

                    steps = data.get("thought_process") or []
                    for step in steps:
                        st.write(f"⚙️ {step}")

                    resp_status = data.get("status", "Done")
                    label = (
                        "🛡️ Guardrails Responded"
                        if "Blocked" in resp_status
                        else "✅ Answer Synthesized"
                    )
                    status_box.update(label=label, state="complete", expanded=False)
                except Exception as e:
                    logfire.error(f"❌ UI-Backend Connection Failed: {e}")
                    status_box.update(label="❌ Connection Failed", state="error")
                    st.error(f"Could not reach backend at `{base_url}` ({e}).")
                    st.stop()

            latency = time.perf_counter() - t0
            full_answer = data.get("answer") or "No response returned."
            sources = data.get("sources") or []

            placeholder = st.empty()
            words = full_answer.split(" ")
            rendered = []
            for i, w in enumerate(words):
                rendered.append(w)
                if i % 6 == 0 or i == len(words) - 1:
                    placeholder.markdown(" ".join(rendered) + (" ▌" if i < len(words) - 1 else ""))
                    time.sleep(0.015)

            assistant_record = {
                "role": "assistant",
                "content": full_answer,
                "thought_process": steps,
                "sources": sources,
                "status": resp_status,
                "latency": latency,
            }
            _render_assistant_meta(assistant_record)
            st.session_state.messages.append(assistant_record)
            logfire.info("✅ Chat cycle completed successfully.")
