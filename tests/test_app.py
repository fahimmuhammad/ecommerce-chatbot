from streamlit.testing.v1 import AppTest


def test_app_answers_faq_without_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    at = AppTest.from_file("../streamlit_app.py", default_timeout=120).run()
    assert not at.exception
    at.chat_input[0].set_value("How long does a refund take?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "5 to 7 business days" in text
