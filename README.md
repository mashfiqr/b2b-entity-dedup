# b2b-entity-dedup

Probabilistic record linkage and graph clustering engine for deduplicating B2B supplier, factory, and trade-directory records.

![Entity Resolution Evaluation Report](docs/screenshot_dedup_report.png)

## Why This Exists
Trade directories and sourcing CRMs routinely ingest overlapping records from exhibition registration sheets, buyer Excel exports, and web forms. The same factory appears as `Apex Footwear Ltd.`, `APEX FOOTWEAR LIMITED (Unit-2)`, and `Apex Footwear, Gazipur`—breaking search, reporting, and billing. Exact string matching misses legal-suffix and typo variants, while naive pairwise matching scales at $O(N^2)$.

## Architecture
1. **Domain Canonicalization**: Strips legal suffixes (`Ltd.`, `Limited`, `Pvt.`, `Industries`, `(Unit-N)`), normalizes Bangladesh phone numbers to last-8 digits, and filters out free webmail domains (`gmail.com`, `yahoo.com`) so shared free email providers never cause false merges.
2. **Multi-Pass Blocking**: Indexes records by 3-char prefix, consonant skeleton, normalized phone, and corporate domain—cutting candidate pairs by **97.95%** while retaining **100.0%** blocking recall.
3. **L2-Regularized Logistic Linkage (L-BFGS-B)**: Scores candidate pairs across 7 engineered similarity signals (character 3-gram TF-IDF cosine, Jaro-Winkler, token Jaccard, exact clean name, phone match, corporate domain match, city match).
4. **3-Tier Policy & Graph Clustering**: Auto-merges high-confidence pairs (`p >= 0.80`) via `scipy.sparse.csgraph.connected_components` and routes borderline pairs (`0.40 <= p < 0.80`) to a human review queue.

## Measured Evaluation (Strict Unseen-Entity Split: 90 Records / 40 Entities)
Reproducible via `PYTHONPATH=. python3 src/evaluate.py`:

| Metric | Measured Result |
| :--- | ---: |
| Candidate Pair Reduction | **97.95%** (4,005 → 82 pairs) |
| Blocking Recall | **100.0%** |
| Pairwise Precision (Auto-Merge) | **94.74%** |
| Pairwise Recall (Auto-Merge) | **100.00%** |
| Pairwise F1 | **97.30%** |
| Pairs Routed to Human Review | **6** |

## Quickstart
```bash
pip install -r requirements.txt
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 src/evaluate.py
```
