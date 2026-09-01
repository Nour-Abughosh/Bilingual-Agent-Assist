# Token Ratio: Arabic vs English

Measured with `tiktoken`'s `cl100k_base` encoding over every real section's
text (`Ingestion/chunking.py`'s `token_ratio()`) - the full FAQ/short-code
answer text from all 14 HTML pages, per language, not a synthetic sample.

## Assumption stated up front

`cl100k_base` is a practical stand-in for "a modern tokenizer," not
necessarily the exact tokenizer whatever LLM this project ends up calling in
Task 4 uses. Different tokenizers vary in exact byte-pair-encoding
vocabulary, but the *direction and rough magnitude* of the English/Arabic gap
below is a structural property of how these tokenizers are trained (mostly
on Latin-script, English-heavy web text), not an artifact of this specific
encoding choice - any BPE tokenizer not specifically trained with heavy
Arabic representation will show the same pattern.

## Measured

| Language | Tokens per 100 characters |
|---|---|
| English | 20.9 |
| Arabic | 66.1 |

**Arabic costs ~3.16x more tokens than English for the same amount of
visible text** (66.1 / 20.9 ≈ 3.16).

## Why

`cl100k_base`'s vocabulary was built overwhelmingly from English/Latin-script
text, so common English words and even multi-character chunks of English
often map to a single token. Arabic script isn't well represented in that
vocabulary, so the tokenizer frequently falls back to encoding Arabic text
byte-by-byte or in small sub-character fragments - it takes several tokens to
represent what would be one token's worth of English.

## What this means for chunk size

A character-count-based size limit (fixed-size or sentence-based chunking)
that's tuned against English content will produce Arabic chunks with **~3x
more tokens** at the same character length. Concretely, from
`chunking-comparison.md`'s measurements at a shared 500-character fixed-size
limit: English fixed-size chunks average 103.3 tokens, Arabic fixed-size
chunks at the *same character limit* average 325.9 tokens - a 3.15x gap,
matching the measured ratio almost exactly.

Two consequences:

- **If a downstream token budget matters** (an embedding model's max input
  length, or an LLM's context window in Task 4), the same character limit
  that's safe for English can silently overflow for Arabic. Arabic chunk
  sizing should target roughly **1/3 the character limit** used for English
  to land on a comparable token count.
- **This is exactly why structure-based chunking (the chosen strategy - see
  `chunking-comparison.md`) is the more robust choice for this project**: it
  has no character-limit parameter to retune per language in the first
  place. Its chunk size is whatever the real answer's length is, so this
  ratio never has to be manually compensated for.

## What this means for cost

Embedding and LLM API costs are charged per token. For the same underlying
information, **Arabic content costs roughly 3.16x more per query to embed
and to send as context** than the equivalent English content. This is a real
per-query cost difference to budget for, not just a chunking detail - a
contact-center agent asking the same question in Arabic instead of English
costs measurably more to serve, and that gap should be visible when Task 3
totals the corpus's embedding cost and Task 4 reports token cost per `/ask`
call.
