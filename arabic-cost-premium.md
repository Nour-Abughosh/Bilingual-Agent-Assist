# Arabic Cost Premium

**Measured directly, across two separate configurations, both times positive and in a consistent range:**

| Configuration | EN cost/query | AR cost/query | Arabic premium |
|---|---|---|---|
| `top_k=5` (old default) | $0.000201 | $0.000218 | **+8.5%** |
| `top_k=4` (current) | $0.000182 | $0.000200 | **+9.9%** |

Arabic costs roughly **8.5-9.9% more per query than English**, consistently across both measured configurations — not a one-off artifact of a single run.

## Why, and why it's honest to report separately

The LLM itself bills identically per token regardless of language — there is no separate Arabic pricing. The premium exists because **Arabic requires more tokens to express the same spoken content than English does**. This was independently confirmed earlier in this project (`token-ratio.md`, from the original reranker-latency investigation): Arabic text measured roughly **3.16x the tokens per visible character** of English for equivalent content. A longer, more content-token-dense answer or context costs more per query purely as a mechanical consequence of tokenization, not because Arabic is treated differently anywhere in the pipeline.

This is exactly why a single blended cost-per-query number would be misleading for planning purposes: budgeting for a bilingual contact center using an English-only cost figure will under-estimate real spend once Arabic traffic share is known, by roughly this same 8.5-9.9% margin per Arabic query.

## Using this number for planning

For a traffic split of `p`% Arabic, `(100-p)`% English, blended average cost per query ≈ `EN_cost × (1 + 0.09 × p/100)` (using the ~9% midpoint of the two measured premiums). At a 50/50 split, blended cost per query lands roughly 4.5% above the English-only figure — small in absolute terms at current per-query costs (fractions of a cent), but worth carrying forward explicitly into any cost projection rather than quietly using the cheaper English number for both languages.
