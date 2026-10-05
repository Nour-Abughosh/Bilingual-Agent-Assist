"""
Streamlit frontend for the /ask endpoint - a chat-style UI for a contact-
center agent, so the API can be demoed/used without curl or Swagger (which
can't render the streaming NDJSON response - see README.md).

Run: streamlit run frontend/app.py
Requires the API running and reachable at the URL set in the sidebar
(defaults to http://localhost:8000, matching both bare-metal `uvicorn` and
the Docker Compose `api` service's published port).
"""

import json
import time

import requests
import streamlit as st

st.set_page_config(page_title="Agent Assist", page_icon="🟠", layout="centered")

if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: question, language, answer, sources, refused, relevance_score

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value="http://localhost:8000")
    language = st.selectbox("Language", ["Auto-detect", "English", "Arabic"])
    language_param = {"Auto-detect": None, "English": "en", "Arabic": "ar"}[language]
    top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=10, value=4)  # matches config.TOP_K
    st.divider()
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()

st.title("🟠 Agent Assist")
st.caption("Bilingual RAG for Orange Jordan support documentation")


def rtl_html(text: str) -> str:
    """Arabic reads right-to-left; Streamlit's markdown doesn't set that by
    default, so Arabic answers render with correct alignment/direction."""
    escaped = text.replace("<", "&lt;").replace(">", "&gt;")
    return f'<div dir="rtl" style="text-align: right; font-size: 1rem;">{escaped}</div>'


def render_turn(turn: dict) -> None:
    with st.chat_message("user"):
        if turn["language"] == "ar":
            st.markdown(rtl_html(turn["question"]), unsafe_allow_html=True)
        else:
            st.write(turn["question"])

    with st.chat_message("assistant"):
        if turn["refused"]:
            st.warning("Not covered / out of scope")
        if turn["answer"]:
            if turn["language"] == "ar":
                st.markdown(rtl_html(turn["answer"]), unsafe_allow_html=True)
            else:
                st.write(turn["answer"])
        if turn["sources"]:
            with st.expander(f"{len(turn['sources'])} source(s) · relevance {turn['relevance_score']:.3f}"):
                for i, s in enumerate(turn["sources"], 1):
                    st.markdown(
                        f"**[{i}]** `{s['source_file']}` → *{s['section'] or '(intro)'}* "
                        f"— score {s['score']:.3f}"
                    )
        if turn.get("token_cost"):
            tc = turn["token_cost"]
            st.caption(
                f"tokens: {tc['prompt_tokens']} prompt + {tc['completion_tokens']} completion "
                f"= {tc['total_tokens']} total"
            )
        if turn.get("retrieval_time") is not None:
            # retrieval_time = time until the "meta" event arrives, i.e. the
            # retrieve()+rerank() cost only, before any LLM generation starts -
            # isolates reranker latency from generation latency, since a slow
            # reranker (e.g. bge-reranker-v2-m3, ~26-42s/query on CPU - see
            # hybrid-results.md) shows up here specifically, not in
            # generation time.
            st.caption(
                f"⏱️ retrieval: {turn['retrieval_time']:.2f}s · "
                f"total round-trip: {turn['total_time']:.2f}s"
            )


for turn in st.session_state.history:
    render_turn(turn)


def ask(question: str) -> dict:
    """POSTs to /ask and consumes the NDJSON stream, updating a live
    placeholder as tokens arrive. Returns the completed turn dict."""
    turn = {
        "question": question,
        "language": None,
        "answer": "",
        "sources": [],
        "relevance_score": None,
        "refused": False,
        "token_cost": None,
        "retrieval_time": None,
        "total_time": None,
    }

    payload = {"question": question, "language": language_param, "top_k": top_k}

    t0 = time.monotonic()
    try:
        # 180s, not the previous 60s - bge-reranker-v2-m3 alone measured at
        # 26-42s/query on CPU (hybrid-results.md), on top of LLM generation
        # time, so 60s was no longer enough headroom once both languages
        # got reranked with it.
        resp = requests.post(f"{api_url}/ask", json=payload, stream=True, timeout=180)
    except requests.exceptions.ConnectionError:
        st.error(f"Can't reach the API at {api_url} - is it running? (`docker compose up -d` or `uvicorn api.app:app`)")
        return turn

    if resp.status_code != 200:
        try:
            body = next(resp.iter_lines())
            err = json.loads(body)
            st.error(f"{err.get('error', 'error')}: {err.get('message', resp.text)}")
        except Exception:
            st.error(f"API returned {resp.status_code}: {resp.text}")
        return turn

    placeholder = st.empty()
    with st.chat_message("assistant"):
        answer_placeholder = st.empty()

    for line in resp.iter_lines():
        if not line:
            continue
        event = json.loads(line)

        if event["type"] == "meta":
            turn["language"] = event["detected_language"]
            turn["sources"] = event["sources"]
            turn["relevance_score"] = event["relevance_score"]
            turn["refused"] = event["refused"]
            turn["retrieval_time"] = time.monotonic() - t0

        elif event["type"] == "token":
            turn["answer"] += event["text"]
            if turn["language"] == "ar":
                answer_placeholder.markdown(rtl_html(turn["answer"]), unsafe_allow_html=True)
            else:
                answer_placeholder.write(turn["answer"])

        elif event["type"] == "done":
            turn["answer"] = event["answer"]
            turn["token_cost"] = event["token_cost"]
            turn["total_time"] = time.monotonic() - t0

        elif event["type"] == "error":
            st.error(f"{event['error']}: {event['message']}")

    placeholder.empty()
    return turn


question = st.chat_input("Ask a question in English or Arabic...")
if question:
    with st.chat_message("user"):
        st.write(question)  # language not known yet at this point - plain LTR echo
    turn = ask(question)
    st.session_state.history.append(turn)
    st.rerun()
