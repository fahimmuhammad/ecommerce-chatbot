# ShopSmart Assistant: GenAI e-commerce chatbot

A chatbot for an online shop that first **routes** each message with
[semantic-router](https://github.com/aurelio-labs/semantic-router), then sends it to the right handler:

| Route | Handler |
|---|---|
| **FAQ** (returns, delivery, payments…) | Retrieve the closest FAQ entries from **Chroma**, let the LLM answer only from them |
| **Product search** | **Text-to-SQL**: the LLM writes a SQLite query over a catalogue of 19,591 real products, the query runs read-only, the LLM summarises the rows |
| **Small talk** | Short friendly reply |
| **Off-topic** | Polite refusal, no LLM call |

Built with Python, Streamlit, semantic-router, ChromaDB, SQLite and any OpenAI-compatible LLM
(Groq's free `llama-3.3-70b-versatile` by default).

![App screenshot](docs/screenshot.png)

## Why route first?

Routing by embedding similarity takes a few milliseconds, costs nothing and is deterministic.
The LLM is only called once the bot knows *what kind* of question it is, so each handler gets a
focused prompt, and off-topic questions never reach the LLM at all.

## Results

**Routing** (`scripts/eval_router.py`, results in `reports/router_eval.json`):

| | Queries | Accuracy |
|---|---|---|
| Tuning set (`data/route_eval.csv`) | 115 | 93.0% |
| **Held-out test set** (`data/route_test.csv`) | 48 | **93.8%** |

Per-route recall on the test set: FAQ 94%, product search 100%, small talk 100%, off-topic 67%.
The tuning set was used while designing the routes (the off-topic guard route was added after
reading its errors), so only the separate test set, written afterwards and scored once, gives an
unbiased number. 48 queries is a small sample, so read it as "roughly 9 in 10", not a precise figure.

**Text-to-SQL**: `scripts/eval_sql.py` scores execution accuracy on 25 questions with hand-written
gold queries (`data/sql_eval.csv`), comparing query *results*, not SQL text. It needs an LLM key,
so no score is committed yet: run it with your key to get one for your model.

## How it works

```
message ──► semantic-router (MiniLM embeddings, 4 routes, 73 example utterances)
              ├─ faq ───────────► Chroma top-3 FAQ entries ──► LLM answer grounded in them
              ├─ product_search ► LLM writes SQL ──► read-only SQLite ──► LLM summary + table
              │                    (on an SQL error, the error goes back to the LLM for one retry)
              ├─ small_talk ────► LLM, one or two sentences
              └─ off_topic ─────► fixed refusal
```

- **Embeddings:** `all-MiniLM-L6-v2` through ONNX Runtime (Chroma's built-in model), used for both
  the router and the FAQ store. No PyTorch, no embedding API key.
- **Safe SQL:** the database is opened read-only (`mode=ro`), an SQLite authorizer allows only
  reads (so `DELETE`, `ATTACH`, `PRAGMA`, recursive CTEs are refused even inside a `WITH`), only one
  statement can run, a progress handler stops runaway queries, and at most 50 rows come back.
  The tests check each of these.
- **No key?** Routing and FAQ retrieval still work: the app shows the best-matching FAQ answer
  as it is. Product search needs the LLM.

More detail in [docs/methodology.md](docs/methodology.md).

## Data

- **Products:** `data/products.db`, built by `src/shopbot/build_db.py` from the
  [*Flipkart Products*](https://www.kaggle.com/datasets/PromptCloudHQ/flipkart-products) sample
  (20,000 products crawled in 2016) published by PromptCloud on Kaggle, licensed CC BY-SA 4.0. Cleaning: duplicate IDs removed, category tree split into
  category / subcategory / product type, about 330 rows without a real category dropped, discount computed.
  The derived database is shared under the same licence.
- **FAQ:** `data/faq.csv`, 30 policy answers written for a fictional shop, *ShopSmart*.
  They are sample content, not any real retailer's policies.

## Run it

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...            # free at https://console.groq.com (optional, see above)
streamlit run streamlit_app.py
```

Other providers: pick OpenAI or a local Ollama server in the sidebar, or set `LLM_BASE_URL`,
`LLM_MODEL` and `LLM_API_KEY`. On Streamlit Community Cloud, put the key in the app's secrets as
`GROQ_API_KEY`.

```bash
pip install -r requirements-dev.txt
pytest -q                          # 25 tests, no LLM key needed (a scripted fake LLM is used)
python scripts/eval_router.py      # re-tune and re-score the router
GROQ_API_KEY=... python scripts/eval_sql.py
```

## Project layout

```
src/shopbot/
  router.py      semantic-router routes and the tuned router
  faq.py         Chroma FAQ store and grounded answers
  sql.py         text-to-SQL prompt, sandboxed execution, retry, answer
  chat.py        ShopBot: route → handler
  embeddings.py  MiniLM (ONNX) encoder shared by router and Chroma
  llm.py         OpenAI-compatible client (Groq, OpenAI, Ollama)
  build_db.py    CSV → SQLite
data/            products.db, faq.csv, routing and SQL evaluation sets
scripts/         eval_router.py, eval_sql.py
tests/           unit tests and a Streamlit AppTest
```

## Licence

Code: MIT. Product data: CC BY-SA 4.0 (see Data).
