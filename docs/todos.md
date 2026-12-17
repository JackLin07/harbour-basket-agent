# Open work

The live 30-case run on 17 Dec 2026, 11:01 am Sydney scored 30/30
tool-match (mean F1 0.982) and 29/30 on the judge. The table is in the
README. `evals/results/latest.md` is still gitignored.

## Done on that run

- [x] **E15, missing butter refund.** The loop now calls `report_issue` before it will say an issue is logged, and it calls `check_order` when the customer asks for a refund on a named order. This run logged the issue and read ORD-5003. Judge 5.0. Tool F1 is 0.80 because it also retrieved the refund policy.
- [x] **E10, out-of-stock raspberries.** Judge 5.0. The reply stays with the search result.
- [x] **E20, refund timing.** Judge 5.0. The reply uses the policy's 3 business days.
- [x] **E21, allergen honesty.** Judge 5.0. The reply reports the biscuit record, tells the customer to check the pack, and the loop adds the synthetic-data note.
- [x] **E28, lactose-free milk.** Judge 5.0. The reply no longer calls the dairy product out of stock.
- [x] **Real embeddings.** `pip install 'harbour-basket-agent[rag]'` loads `sentence-transformers/all-MiniLM-L6-v2`. Compared with the hashing fallback in [`docs/embedding-comparison.md`](embedding-comparison.md). MiniLM ranked the right chunk first on all six questions. Hashing missed the refund-timing sentence and the avocado.
- [x] **Score table in the README.** The 17 Dec table is in the eval section.

## Still open

- [ ] Add `XAI_API_KEY` as a GitHub Actions secret so the optional `eval` job runs `--agent real`. It is skipped while the secret is absent. Do not commit the key.
- [ ] **E04, nut-free lunchbox snacks.** Tool-match passed. The judge scored it 3.0 because the reply invented a gelatine claim and mislabelled a biscuit. The system prompt already says to state only facts from tool results. This one still slipped through.
