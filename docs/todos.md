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

## Skills to demonstrate (so they can honestly go on the CV)

- [ ] **pytest.** `tests/` already has offline tests for tools, the retriever and the loop, one `service` fixture, and a `ScriptedLLM`. Move the scripted LLM into `conftest.py` as a reusable mock-LLM fixture, add parametrized edge cases (retriever with no match, tool errors, loop hitting max iterations), add a coverage report (`pytest-cov`), and fail CI below a set coverage level.
- [ ] **Eval harness.** The runner already loads `evals/test_cases.yaml`, scores tool-match and F1, calls the judge, has a CLI (`--agent`, `--cases`, `--out`) and writes `latest.json`/`latest.md`. The gaps: validate cases against a schema, commit a dated results file (results are gitignored today), add a `--min-tool-match` / `--min-judge` threshold that exits non-zero on a regression, and run the offline dummy-agent check in CI on every PR.
- [ ] **LLM client interface.** `llm/client.py` already has an `LLMClient` protocol, xAI/OpenAI/Azure/Anthropic clients, a `build_client` factory, and per-response token usage. The gaps: make timeouts and retries configurable with backoff, add a mock provider for offline runs, and log tokens, latency and estimated cost per call to the trace.
- [ ] **TypeScript/React.** Build a small Vite + React + TypeScript chat UI in `web/` that sends messages to the agent through a thin HTTP wrapper and shows each tool call with its arguments and result.
- [ ] **C#/.NET.** Add a small .NET console client in `clients/dotnet/` that starts the MCP server over stdio, lists its tools and calls one (for example `search_products`), printing the result.
