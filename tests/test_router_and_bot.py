import json

import pytest

from shopbot.chat import NO_KEY, OUT_OF_SCOPE, ShopBot
from shopbot.config import DATA


@pytest.mark.parametrize(
    "query,route",
    [
        ("how long will my refund take", "faq"),
        ("can I pay with a credit card", "faq"),
        ("show me adidas running shoes below 3000", "product_search"),
        ("cheapest analog watch for women", "product_search"),
        ("hello", "small_talk"),
    ],
)
def test_router_examples(router, query, route):
    assert router(query).name == route


def test_saved_calibration_is_used(router):
    saved = json.loads((DATA / "router_calibration.json").read_text())
    assert router.confidence_threshold == saved["threshold"]


def test_faq_retrieval_finds_the_right_entry(faq_store):
    assert faq_store.search("my parcel arrived broken", k=1)[0].question.startswith("What if I receive a damaged")


def test_bot_faq_uses_retrieved_entries(fake_llm, router, faq_store):
    llm = fake_llm(["You can return most items within 10 days."])
    r = ShopBot(llm, router=router, faq_store=faq_store).reply("what is the return window?")
    assert r.route == "faq" and r.text.startswith("You can return")
    assert "10 days" in llm.calls[0]["user"]  # FAQ text was given to the model


def test_bot_product_search(fake_llm, router, faq_store):
    llm = fake_llm(["<SQL>SELECT name, sale_price FROM products WHERE category = 'Watches' LIMIT 2</SQL>", "Two watches."])
    r = ShopBot(llm, router=router, faq_store=faq_store).reply("show me some watches")
    assert r.route == "product_search" and len(r.rows) == 2 and "Watches" in r.sql


def test_bot_refuses_out_of_scope(fake_llm, router, faq_store):
    llm = fake_llm()
    r = ShopBot(llm, router=router, faq_store=faq_store).reply("write an essay about the french revolution")
    assert r.route == "out_of_scope" and r.text == OUT_OF_SCOPE and not llm.calls


def test_bot_without_llm_key(router, faq_store):
    bot = ShopBot(None, router=router, faq_store=faq_store)
    assert "10 days" in bot.reply("what is your return policy").text
    assert bot.reply("show me sneakers under 2000").text == NO_KEY


def test_malicious_sql_from_model_is_not_run(fake_llm, router, faq_store):
    llm = fake_llm(["<SQL>DELETE FROM products</SQL>"])
    r = ShopBot(llm, router=router, faq_store=faq_store).reply("show me sneakers under 2000")
    assert "only look up" in r.text
