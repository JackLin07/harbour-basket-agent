# Hashing embedder vs sentence-transformers

Compared on 17 Dec 2026 with `sentence-transformers/all-MiniLM-L6-v2` against
the toy hashing embedder. Each query asked for the top 3 chunks in one source.
A hit counts when the chunk that actually answers the question is rank 1.

| Question | Source | Hashing rank of the right chunk | MiniLM rank |
|---|---|---|---|
| When is delivery free? | policy | 2. The intro chunk ranked above the $50 fee section. | 1. Fees and thresholds. |
| How long until a refund comes back? | policy | Not in the top 3. The top hit was the 48-hour reporting section, not "3 business days". | 1. How refunds are paid. |
| Ripe avocado | catalogue | Not in the top 3. Flour ranked first. | 1. Hass Avocados (HB-1001). |
| Gluten-free pasta | catalogue | 2. A dishwasher-tablet chunk ranked first. | 1. Banksia Gluten Free Pasta Spirals (HB-5038). |
| Lactose-free full cream milk | catalogue | 1. HB-3003. The shared tokens "milk" and "cream" are enough for hashing. | 1. HB-3003. |
| Fresh raspberries | catalogue | 2. Sugar ranked first. | 1. HB-1017, with frozen mixed berries second. |

Hashing is fine as an offline wiring check. It is a poor policy retriever:
the refund-timing question never surfaced the sentence the judge expects.
MiniLM put the right passage first on all six questions. `retrieve_knowledge`
uses MiniLM when the `rag` extra is installed, and falls back to hashing with
a warning when it is not.
