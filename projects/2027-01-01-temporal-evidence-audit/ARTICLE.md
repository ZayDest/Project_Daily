# The answer is correct. Is the evidence valid at that date?

**January 1, 2027 | AI-assisted technical research note**

A retrieval system can locate a highly relevant document and still fail a historical question. Consider a fictional makerspace that announces a change to its session limit on day 7, effective day 12. A question about day 9 must use the earlier version. Conversely, a correction published on day 15 may apply retroactively to day 8, but it was not available to someone answering on day 10.

This is not just recency. There are two questions: **when was a fact applicable, and when was the evidence knowable?** Recent work makes this distinction worth evaluating. Nam et al.'s [TimelyRAG, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.398/) incorporates temporal information into ranking documents whose amendments coexist with older content. An October 2026 preprint by Song, Zhuang and Shi, [Temporal State Tracking Memory](https://arxiv.org/abs/2610.21900), explores preserving versions and indicating their historical status before generation. These are research pointers, not performance claims about this project.

## An explicit evidence gate

This experiment uses fictional numeric rules and structured metadata rather than an LLM. Each document has scope, topic, publication, effective interval and explicit precedence. Before selecting a fact, the resolver checks the requested scope and topic, then rejects documents published beyond the query's knowledge cutoff or outside the effective interval. Among the valid records, it chooses the highest declared precedence; tied contradictory records produce an explicit conflict, and a withdrawal produces no numeric answer.

The output is structured: status, value if applicable, and evidence identifiers. This lets us test retrieval integrity without conflating it with the quality of generated prose.

## A controlled benchmark

Twelve hand-labeled scenarios are instantiated under 40 random seeds, for 480 cases with randomized values, distractors and order. We compare a simple scope/topic plus latest-publication ranking, that same ranking with a publication cutoff, and the rule-based resolver. Exact joint correctness requires both the right answer state/value and the expected evidence set.

| Method | Joint correct | State/value correct | Future-publication citations | Inapplicable-evidence citations |
|---|---:|---:|---:|---:|
| Lexical + recency | 160/480 | 240/480 | 74 | 240 |
| Publication cutoff | 200/480 | 280/480 | 0 | 200 |
| Temporal resolver | 480/480 | 480/480 | 0 | 0 |

The publication cutoff eliminates future-publication citations by design but still fails on announced future-effective versions, expiry, scope mismatch and conflicts. A correct numeric value alone is not sufficient: the same-value future-effective version produces an exact evidence mismatch in all 40 instances. The exact-evidence metric also requires the full set of tied corroborating sources; a single valid source may be adequate under a different rubric.

## What should be audited next?

Keep the two dates distinct rather than substituting the document's upload time for its applicability period. Carry scope, authority and evidence IDs through the answer. Treat missing metadata or equal-priority disagreements as reasons to investigate rather than opportunities to guess. Evaluate both the evidence selector and the downstream generator before enabling any real workflow.

The 100% result here is unsurprising on purpose-built fixtures with complete metadata and full retrieval. The experiment checks the behavior of the rules, not whether real systems can infer those rules reliably. A next evaluation should introduce missing or contradictory timestamps, top-k retrieval loss, independently labeled human-authored documents, and a separate generated-answer score. No LLM or proprietary data was used; no production or commercial impact was measured.

[Run the benchmark](README.md) and inspect the [scenario-level counts](results.json).
