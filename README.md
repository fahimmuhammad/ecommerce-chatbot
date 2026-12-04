# ShopSmart Assistant: GenAI e-commerce chatbot

A chatbot for an online shop that first **routes** each message with
[semantic-router](https://github.com/aurelio-labs/semantic-router), then sends it to the right handler:

| Route | Handler |
|---|---|
| **FAQ** (returns, delivery, payments…) | Retrieve the closest FAQ entries from **Chroma**, let the LLM answer only from them |
| **Product search** | **Text-to-SQL** (`scripts/eval_sql.py`, 25 questions with hand-written gold queries in
`data/sql_eval.csv`, compared by query *results*, not SQL text), with `openai/gpt-oss-120b` on Groq:

| Run | Execution accuracy |
|---|---|
| 1 | 92% (23 / 25) |
| 2 | 88% (22 / 25) |

The model is not fully deterministic even at temperature 0, so two runs differ by one question.
The misses are filters that are too loose, for example `subcategory LIKE '%Men%'`, which also
matches "Women's Footwear". Latest run, with every generated query: `reports/sql_eval.json`.
Sample end-to-end replies: `reports/bot_samples.json`. Both come from the manual *LLM evaluation*
workflow, which reads the `GROQ_API_KEY` repository secret.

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
