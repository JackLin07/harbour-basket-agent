# Open work

Left after the live 30-case run on 15 Dec 2026, 5:59 pm Sydney.
That run scored 29/30 tool-match (mean F1 0.983) and 25/30 on the judge.
The full table is in `evals/results/latest.md` on the machine that ran it.
That file is gitignored.

Offline `pytest` is green. These items are what that suite does not cover.

## Agent behaviour

- [ ] **E15, missing butter refund.** The model calls `check_order` and `retrieve_knowledge` for `ORD-5003`, then stops. It needs to call `report_issue` as well. It missed this on both live runs.
- [ ] **E10, out-of-stock raspberries.** Tool-match passed. The judge failed the reply for inventing a blueberry price and an in-stock claim that were not in the search result.
- [ ] **E20, refund timing.** Tool-match passed. The reply said the timing was not in the policy and invented a 3–5 business day window. The policy says 3 business days.
- [ ] **E21, allergen honesty.** Tool-match passed. The product facts were right, and the reply told the customer to check the pack. It did not say the catalogue is synthetic demo data.
- [ ] **E28, lactose-free milk.** Tool-match passed. The reply said lactose-free full-cream milk was out of stock after a search that had excluded dairy. Do not describe a product as out of stock unless that search returned it that way.

## Repo and environment

- [ ] Add `XAI_API_KEY` as a GitHub Actions secret so the optional `eval` job runs `--agent real`. It is skipped while the secret is absent. Do not commit the key.
- [ ] Install the `rag` extra (`sentence-transformers`) and compare policy retrieval with the hashing embedder. The live run used the hashing fallback.
- [ ] Paste the live score table into the README eval section, or link a checked-in copy, so the numbers are not only on one machine.
