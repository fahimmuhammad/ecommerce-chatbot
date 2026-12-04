# Methodology

## 1. Catalogue database

The Flipkart sample has one row per product with a JSON-like category path such as
`Footwear >> Men's Footwear >> Sports Shoes >> …`. `build_db.py` keeps the first three levels as
`category`, `subcategory` and `product_type`, parses prices, turns "No rating available" into NULL
(91% of products have no rating), and computes `discount_pct`. Categories with fewer than 10 rows
were almost always product names in the wrong field, so those 329 rows are dropped.
Indexes on category, brand and price keep queries fast.

`brand` is missing for about 30% of products, although the brand usually starts the product name.
Instead of guessing brands, the SQL prompt tells the model to match `brand LIKE … OR name LIKE …`.

## 2. Routing with semantic-router

Each route has example utterances (24 FAQ, 22 product search, 12 small talk, 15 off-topic).
A message is embedded with MiniLM and compared with the stored utterances; the route with the
highest score wins (`top_k = 5`).

The off-topic route is a *guard*: without it every message must land on one of the three useful
routes, and a question like "what is 17 times 23" was sent to product search. A confidence
threshold alone could not separate these well; an explicit guard route did.

**Tuning and testing.** `route_eval.csv` (115 labelled queries) was used to design the routes and
pick the aggregation (`max` vs `mean` of the top matches) and the threshold. The best threshold
was 0: with the guard route, no extra threshold helped. A second set, `route_test.csv` (48 queries),
was written afterwards and scored once: 93.8% accuracy. Remaining errors are realistic edge cases,
for example "I want my money back for this shirt" (a refund question that mentions a product).

## 3. FAQ answers (retrieval-augmented)

The 30 FAQ entries are embedded as *question + answer* in a Chroma collection with cosine
distance, so a message can match either the wording of the question or of the answer. The top 3
entries go into the prompt, and the model is told to answer only from them and to say so when the
answer is not there.

## 4. Text-to-SQL

The prompt contains the schema with a description of every column, the list of real category
names (read from the database), rules (which price column to use, how to sort, LIMIT 10) and two
worked examples. The model must wrap the query in `<SQL>` tags; a fenced code block is also accepted.

Execution is sandboxed:

| Risk | Defence |
|---|---|
| Writes, schema changes | read-only connection + authorizer that allows only SELECT/READ/FUNCTION |
| Stacked statements (`; DROP …`) | sqlite3 runs one statement only; refused |
| `WITH … DELETE`, `ATTACH`, `PRAGMA` | refused by the authorizer |
| Runaway joins | progress handler interrupts after ~5M VM steps |
| Huge results | at most 50 rows fetched |

If a generated query fails (for example a wrong column name), the error message is sent back to
the model once so it can correct the query. The rows (up to 20, as CSV) then go to a second prompt
that writes a short answer using only those rows.

**Evaluation.** `scripts/eval_sql.py` compares the results of the generated query with the
results of a hand-written gold query on 25 questions (counts, averages, top-N lists, filters).
Comparing results instead of SQL text means that different but equivalent queries count as correct.

## 5. Limits

- The catalogue is a 2016 snapshot; prices and availability are not live.
- Ratings exist for only 9% of products, so "best rated" questions have few candidates.
- The router test set is small (48 queries).
- The text-to-SQL score depends on the LLM; it has to be measured with your chosen model.
