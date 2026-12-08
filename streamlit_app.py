"""ShopSmart assistant: a GenAI e-commerce chatbot.

semantic-router sends each message to an FAQ handler (Chroma retrieval + LLM) or to
text-to-SQL product search over an SQLite catalogue of ~19,600 products.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from shopbot.chat import ShopBot  # noqa: E402
from shopbot.config import PROVIDERS, LLMSettings  # noqa: E402
from shopbot.faq import FAQStore  # noqa: E402
from shopbot.llm import OpenAICompatibleLLM  # noqa: E402
from shopbot.router import build_router  # noqa: E402

st.set_page_config(page_title="ShopSmart Assistant", page_icon="🛍️", layout="wide")

ROUTE_BADGE = {
    "faq": ("📘 FAQ", "blue"),
    "product_search": ("🔎 Product search (text-to-SQL)", "green"),
    "small_talk": ("💬 Small talk", "gray"),
    "out_of_scope": ("🚫 Out of scope", "red"),
}
EXAMPLES = [
    "What is your return policy?",
    "Show me sports shoes under 1000",
    "Which women's watches have the biggest discount?",
    "Do you deliver outside India?",
    "How many products are there in the Footwear category?",
]


@st.cache_resource
def shared_router():
    return build_router()


@st.cache_resource
def shared_faq():
    return FAQStore()


def secret(name: str) -> str | None:
    try:
        return st.secrets.get(name)
    except Exception:  # no secrets file
        return os.environ.get(name)


with st.sidebar:
    st.title("🛍️ ShopSmart Assistant")
    st.caption("semantic-router · Chroma · text-to-SQL on SQLite")
    provider = st.selectbox("LLM provider", list(PROVIDERS))
    cfg = LLMSettings.from_env(provider)
    env_name = PROVIDERS[provider]["env"]
    app_key = secret(env_name)  # server-side only: never sent to the browser
    typed_key = st.text_input(
        f"API key ({env_name})", value="", type="password",
        placeholder="Using the app's own key" if app_key else "Paste your key",
        help="Optional. Leave empty to use the app's key. A key you type is used only for this session.",
    )  # fmt: skip
    key = typed_key or app_key
    model = st.text_input("Model", value=cfg.model)
    llm = None
    if key or provider.startswith("Ollama"):
        try:
            llm = OpenAICompatibleLLM(LLMSettings(cfg.base_url, model, key or None))
        except ValueError as err:
            st.error(str(err))
    if llm is None:
        st.info("No key: routing and FAQ retrieval still work; product search needs an LLM.")
    show_debug = st.toggle("Show route, SQL and sources", value=True)
    ev = ROOT / "reports" / "router_eval.json"
    if ev.exists():
        r = json.loads(ev.read_text())
        st.markdown(f"**Router test accuracy:** {r['test_accuracy']:.0%} on {r['test_queries']} held-out queries")
    if st.button("Clear chat"):
        st.session_state.messages = []

bot = ShopBot(llm, router=shared_router(), faq_store=shared_faq())
st.session_state.setdefault("messages", [])

st.subheader("Ask about orders and policies, or search the catalogue")
cols = st.columns(len(EXAMPLES))
clicked = None
for c, ex in zip(cols, EXAMPLES, strict=True):
    if c.button(ex, width="stretch"):
        clicked = ex


def render(msg):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and show_debug:
            label, color = ROUTE_BADGE[msg["route"]]
            conf = "" if msg["confidence"] is None else f" · score {msg['confidence']:.2f}"
            st.markdown(f":{color}-badge[{label}{conf}]")
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_debug:
            if msg.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(msg["sql"], language="sql")
            if msg.get("rows") is not None and len(msg["rows"]):
                st.dataframe(
                    msg["rows"], hide_index=True,
                    column_config={"url": st.column_config.LinkColumn("link", display_text="open")},
                )  # fmt: skip
            if msg.get("faq_hits"):
                with st.expander("FAQ entries used"):
                    for h in msg["faq_hits"]:
                        st.markdown(f"**{h.question}** (similarity {h.similarity:.2f})  \n{h.answer}")


for m in st.session_state.messages:
    render(m)

prompt = st.chat_input("e.g. running shoes under 2000") or clicked
if prompt:
    user = {"role": "user", "content": prompt}
    st.session_state.messages.append(user)
    render(user)
    with st.spinner("Thinking…"):
        try:
            r = bot.reply(prompt)
            msg = {"role": "assistant", "route": r.route, "confidence": r.confidence, "content": r.text,
                   "sql": r.sql, "rows": r.rows, "faq_hits": r.faq_hits}  # fmt: skip
        except Exception as err:  # network or provider errors should not crash the chat
            msg = {"role": "assistant", "route": bot.route(prompt)[0], "confidence": None,
                   "content": f"Sorry, the language model call failed: {err}"}  # fmt: skip
    st.session_state.messages.append(msg)
    render(msg)
