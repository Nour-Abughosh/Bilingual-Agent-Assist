# Dataset Statistics: dataset_v1.json

## Counts per type per language
| Type | EN | AR |
|---|---|---|
| simple_factual | 12 | 12 |
| exact_value | 8 | 8 |
| multi_chunk | 8 | 8 |
| should_refuse | 8 | 8 |
| dialect_arabizi / informal_english | 4 | 4 |
| **Total** | **40** | **40** |

**Grand total: 80 items.** 20 of these form matched EN/AR pairs (see `matched_pairs.json`).


## Coverage across source pages
Count of dataset items citing each corpus file (a `multi_chunk` item citing 2-3 files is counted once per file; `should_refuse` items cite no file, by design, since there is no real source):


| Source file | Items referencing it |
|---|---|
| help-center_orange-money.html | 33 |
| help-center_short-codes.html | 15 |
| help-center_fiber-adsl.html | 11 |
| help-center_mobile-lines.html | 11 |
| help-center_international-roaming.html | 7 |
| help-center_bills-payment.html | 4 |
| *(no source — should_refuse)* | 16 |

Coverage is intentionally uneven, not accidental: `orange-money.html` is by far the largest, most complex page in the corpus (fees, limits, Google Pay, CliQ, PIN management, e-vouchers), so it naturally produced the most test items. `bills-payment.html` is a short page with few distinct FAQ entries, so 4 items already covers most of its real content

## Pages not covered yet

- **`mobile_lines.pdf`** and **`orange_money.docx`** — zero dataset items reference either. These are whole-document records from Task 1's DOCX/PDF extraction path (not the structure-based HTML chunking the rest of the dataset draws from), so this eval set currently only exercises the HTML ingestion path, not DOCX/PDF.
- **`help-center.html`** — not applicable; this page was correctly rejected during ingestion as boilerplate-only (no real FAQ content), so there's nothing on it to write test items against.