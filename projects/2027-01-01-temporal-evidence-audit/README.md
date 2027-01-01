# Temporal evidence audit for retrieval-augmented QA

**2027-01-01 | AI-assisted independent research experiment | synthetic data**

A retrieval system can return a fact with the correct value but the wrong source: perhaps an amendment has been announced, although it has not taken effect. An audit needs two clocks, a scope check and an explicit conflict policy.

## Reproduce

Python 3.12.16 was used for the recorded run. Standard library only, no accounts, LLM, downloads or external data.

```sh
python3 -m unittest -v
python3 temporal.py --seeds 40 --output results.json
```

- `temporal.py`: fictional structured records, three selection methods and evaluation.
- `test_temporal.py`: 12 tests for scope, dates, corrections, conflicts, withdrawal, agreement and determinism.
- `results.json`: measured counters and scenario-level joint matches.
- [ARTICLE.md](ARTICLE.md): interpretation and research context.

## Method

Each record has a scope, topic, numeric value or withdrawal, publication day, effective start/end (half-open interval), and an explicit precedence rank. A query has separate effective and knowledge-cutoff days. Days are synthetic relative integers; all records and questions are generated from scratch. Each of 40 seeds instantiates 12 hand-labeled scenarios with a random numeric value, seven irrelevant distractors per query and randomized document order. There are 480 scenario instances, not 480 independent policy designs. Expected outputs are manually specified for each template, independent of the resolver.

Comparison:
1. Lexical/recency proxy: match scope and topic, prefer latest publication, choose one candidate.
2. Publication-cutoff baseline: same, but removes records published after the knowledge cutoff.
3. Temporal resolver: require exact scope and topic, publication at or before knowledge day, effective interval including the requested day; select maximum precedence. Return all tied highest-precedence IDs; if conflicting values/actions, abstain with conflict; withdrawal remains explicit; no valid records means missing.

This is **a structured retrieval/selection layer**, not an LLM benchmark. The baselines are deliberately simple categorical retrieval proxies, not modern learned retrievers. Tie ordering is deterministic.

## Results

| Method | State/value correct | Exact evidence set | Joint state/value + evidence | Queries citing a future publication | Queries citing inapplicable evidence |
|---|---:|---:|---:|---:|---:|
| Lexical + recency | 240/480 (50.0%) | 160/480 | 160/480 (33.3%) | 74 | 240 |
| Publication cutoff | 280/480 (58.3%) | 200/480 | 200/480 (41.7%) | 0 | 200 |
| Temporal resolver | 480/480 (100%) | 480/480 | 480/480 (100%) | 0 | 0 |

Joint score demands the exact status, value and sorted evidence IDs; an incomplete corroborating set counts as a mismatch. A non-exact answer assertion is any affirmative answer without an exact joint match (including correct value but different evidence), not necessarily a false numeric claim. Counts: 320, 280, 0. Citation counters count queries, not citation instances. Full result JSON was identical on repeat execution; all 12 tests passed.

## Limitations

The resolver and hand-labeled templates share an explicit rule specification. Its 100% is a correctness check against constructed scenarios, not evidence of generalization or production RAG accuracy. There is no natural-language parsing, semantic search, incomplete top-k recall, noisy metadata, document extraction, timezone resolution, ranked authority inference or generated-answer faithfulness measurement. Real sources need independently verified temporal scope, provenance and access controls. Same-precedence agreement is counted as all supporting IDs by design; in other applications a subset of sufficient evidence may be acceptable. No public dataset or third-party code was copied.

## Research pointers

- Nam et al. (October 2026), [TimelyRAG](https://aclanthology.org/2026.findings-emnlp.398/), Findings of EMNLP: ranking over overlapping amended documents.
- Song, Zhuang and Shi (October 15, 2026), [Temporal State Tracking Memory](https://arxiv.org/abs/2610.21900), preprint: source-linked versioned memories.

This experiment is an independent toy implementation, not a replication of either paper.
