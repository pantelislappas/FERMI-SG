# FERMI-SG — synthetic social-graph dataset collection (0.1.0-rc1)

**INTERNAL REVIEW — NOT APPROVED FOR PUBLICATION OR REDISTRIBUTION.**
No data or software license has been assigned. Review consortium permissions,
reference-derived parameters and output distribution rights before publication.
This collection is synthetic, not an actual or reconstructed FERMI/X network.
No original training records or notebooks are included. In aggregate-informed
mode the existing reference-derived parameter JSON is retained in each graph
so the generation and verification can be reproduced; it includes aggregate
statistics and a source-file digest. Its publication requires review.

See `collection_summary.json` for the actual graph count and record totals,
`collection_protocol.json` for the exact design and environment, and
`collection_index.csv` or `collection_index.json` for the graph inventory.
A graph is uniquely identified by its size/seed/scenario path. Local post,
account, cascade and edge IDs are scoped to that graph. Matched scenarios
deliberately reuse synthetic populations and event schedules. Do not combine
them as independent observations or split matched graphs across train/test sets.

## Collection structure

| Path | Contents |
|---|---|
| `graphs/<size>/<seed>/<scenario>/` | Full scenario release, graph JSON, CSV tables, exact config, parameters (if informed), independent manifest |
| `task_views/<size>/<seed>/<scenario>/` | Separate feature and evaluation-label CSV files for three tasks |
| `baselines/<size>/<seed>/<scenario>/` | Benchmark metric reports, predictions, ranking results, split and privileged-oracle results |
| `benchmark_aggregates/` | Per-run and seed-aggregated metrics and optional figures for all evaluated sizes |
| `metadata/` | Formal graph JSON schema and data/task/metric dictionaries |
| `code/` | Allowlisted generator, validators, benchmark implementations, experiment configs, dependency pins and tests |
| `collection_manifest.json` | SHA-256 digest of every file except this manifest |
| `collection_progress.jsonl` | Completed graph index rows during generation |

Graph edges point from the referencing post to an earlier referenced post.
Primary edges form cascade trees; secondary references create additional
directed links. Account interactions are projections of post interactions,
not follower relationships. All true labels are synthetic. Simulated sentiment
and bot probabilities are not real-world classifications; influence scores
are computed graph diagnostics, not causal influence. See the metadata
dictionaries and the development documentation in `code/README.md`.

## Task views and permitted features

Task views deliberately omit final influence scores, full-graph engagement
and label columns. Full releases and baseline artifacts still contain
ground truth; this is a transparent research dataset, not a blinded contest.

- **Community recovery:** use `community/features/accounts.csv` and
  `undirected_edges.csv`; only observed accounts with a non-self edge are
  included. The undirected edge weight is the number of post references between
  the two accounts, irrespective of direction or type. Compare predictions to
  `community/labels/communities.csv`. The known group count is in the graph
  configuration. This study uses the full interaction graph retrospectively.
- **Temporal primary-parent prediction:** start with the prefix
  `initial_events.csv` and `initial_primary_edges.csv`, reveal
  `test_event_stream.csv` in chronological event-index order, and rank every
  earlier post in the same known cascade. The target and status for each new
  event are in `labels/test_primary_parents.csv`. Reveal only that event's
  label after scoring, then update history; exclude roots and forced
  one-candidate queries from primary metrics. Do not use future test events,
  future labels, full-graph tables or privileged community labels.
- **Future primary-cascade reach:** use `features/historical_events.csv`
  and `historical_edges.csv` (all edges observed before the fixed cutoff).
  Predict ranking of historical posts; score against
  `labels/future_descendants.csv`, which counts strict primary descendants
  at or after the cutoff. Do not look at the test stream or complete graph.

`task_view_metadata.json` records chronological cutoff, counts, eligibility
and coverage. The default cutoff is 70% of events, top-k is the ceiling of 10%
of the historical posts. See `metadata/task_view_dictionary.csv`.
The oracle in baseline artifacts uses generator parameters and, for community
graphs, true community labels. It is a privileged generator-informed reference,
not a fair deployable predictor or a universal upper bound on performance. Baseline scores do not establish external validity.

## Verification and reproduction

Python 3.12 and pinned dependencies in the code directory were used. From the
collection root, after activating a virtual environment and installing the
listed requirements:

```powershell
python -m pip install -r code/requirements.txt
python -B code/verify_collection.py .
python -B code/verify_collection.py . --manifest-only
```

The first command verifies all collection bytes, all graph releases, matched
input digests and derives the task views again. The second verification mode
skips graph revalidation/view derivation and checks file hashes and indexes.
Run regression tests from the code directory (not the collection root):

```powershell
cd code
python -B -m unittest discover -s tests -v
```

Avoid writing files into the collection after verification; Python imports
may create `__pycache__` directories, so set the environment variable
`PYTHONDONTWRITEBYTECODE=1` or use `python -B` when executing scripts within
the collection. The manifest excludes itself only. If a local file is
added, deleted or modified, verification is expected to fail. Do not
regenerate the manifest as a substitute for investigating a discrepancy.

To generate a single graph outside this collection using the recorded
configuration, run the supplied `code/run.py` with that graph's
`config.json`, and `--account-model` pointing to its `account_model.json`
if informed. Reproduction requires the same parameters and software;
cross-platform floating-point differences can alter bytes, even when
structural metrics match.

## Review checklist before any external publication

- Confirm reference source and derived-model distribution permissions; review
  synthetic output risks and whether the fitted model itself may be published.
- Confirm software and dataset licenses separately; assign owners and reviewers.
- Confirm final dataset version, title, contributor roles, attribution,
  funding acknowledgement, preferred repository and citation details.
- Verify every release and task view; preserve checksums and immutable archive.
- Review limitations: synthetic mechanisms, repeated matched scenarios,
  model-informed oracle baselines, no external real-world validation.

The collection is not a public release and contains no assigned DOI, license,
repository URL or assertion of consortium approval.
