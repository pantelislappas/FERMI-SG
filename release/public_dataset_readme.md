# FERMI-SG — FERMI-inspired synthetic social graph dataset

Version 0.1.0. An offline, synthetic research resource for social graph modelling,
controlled scenario comparisons and reproducible evaluation against known
simulation ground truth. The dataset is inspired by the documented FERMI graph
schema and uses aggregate-informed account parameters where indicated in the
metadata. It contains no original FERMI CSV records, live X records or real
individuals' identifiers. It is not a reconstruction of an actual social network.

## Contents and navigation

| Path | Contents |
|---|---|
| collection_index.csv / .json | One row per graph; paths, counts, configuration and matching digests |
| graphs/{size}/{seed}/{scenario}/ | Full graph JSON, post/edge CSVs, synthetic truth, cascade summaries, account projection, exact configuration and diagnostics |
| task_views/{size}/{seed}/{scenario}/ | Separate permitted features and evaluation labels for three research tasks |
| baselines/{size}/{seed}/{scenario}/ | Benchmark reports, predictions and ranking results |
| benchmark_aggregates/ | Per-run and seed-aggregated benchmark results |
| metadata/ | Formal JSON Schema and field, scenario, task and metric dictionaries |
| models/ | Exact default aggregate-informed model parameters, when applicable |
| provenance/ | Source protocol, summary, manifest and deep-validation receipt |
| dataset_metadata.json | Public version, contributors, license, model and matching software information |
| dataset_manifest.json | SHA-256 inventory of all public dataset files except the manifest itself |
| CITATION.cff / LICENSE | Citation and license |

Use collection_index.csv to select a graph. Each graph directory contains
nodes.csv (one row per post), edges.csv (directed references) and graph.json
(the canonical graph). Edge start_id is the referencing post; end_id is the
earlier referenced post. Primary edges form cascade trees, whereas secondary
references introduce additional links and potentially cross-cascade references.
The account-interaction projection is not a follower network. Local account,
post, cascade and edge IDs are scoped to that graph.

The four scenarios are star, branching, branching_dag and community_dag.
Within a size/seed block, the matched scenarios deliberately reuse synthetic
populations and event schedules while varying graph structure. Total counts
therefore include matched repetitions, and are not counts of unique real
individuals, posts or independent samples. Keep whole matched blocks together
when constructing training/test partitions.

## Research tasks and permitted features

Read metadata/task_view_dictionary.csv for column definitions; see the exact
cutoff and eligibility counts in each task_view_metadata.json.

- **Community recovery:** retrospective full interaction graph. Use
  community/features/accounts.csv and undirected_edges.csv. Only observed
  accounts with a non-self edge are eligible. Edge weights count interactions
  regardless of direction/type. Evaluate against community/labels/communities.csv.
  The known group count is in the graph configuration.
- **Temporal primary-parent prediction:** start from the initial events and
  primary edges in temporal_parent/features/. Reveal test events chronologically,
  rank earlier posts in the same known cascade, then reveal only the current
  event's target in temporal_parent/labels/test_primary_parents.csv to update
  history. Exclude root and forced one-candidate queries from primary metrics.
- **Future primary-cascade reach:** use only the historical events and historical
  edges in future_reach/features/. Rank historical posts using the target
  future_reach/labels/future_descendants.csv, which counts strict primary
  descendants at or after the chronological cutoff. The default cutoff is 70%
  of events; the top-k evaluation uses the ceiling of 10% of historical posts.

The complete graph and benchmark outputs intentionally include synthetic truth.
For fair temporal evaluation, do not use full-graph metrics, future observations
or unrevealed ground truth as inputs. Privileged generator-informed oracle
comparisons are not deployable baselines or general performance upper bounds.

## Verify and reproduce

Extract the dataset and matching software archives into separate directories
FERMI-SG-dataset and FERMI-SG-code. Follow the software README to install Python
3.12 dependencies. From the software directory:

```bash
python -B verify_public_release.py --code . --dataset ../FERMI-SG-dataset --manifest-only
python -B verify_public_release.py --code . --dataset ../FERMI-SG-dataset
```

The manifest checks all public bytes and matches graph, task and benchmark files
to the original verified source inventory. The second command also independently
validates each graph and recomputes task views; it may take several minutes.
The original review-stage source manifest references internal files that do not
form part of this dataset. Use the public verifier, not the original collection
verifier on this public directory. The preserved source metadata may refer to
internal review/approval status: those fields describe the historical source
collection, while dataset_metadata.json records the actual public package status.

All necessary generation configurations and model parameters are included.
The matching software provides documented commands for creating new graphs,
changing research assumptions and running validation/benchmark tools without
access to original FERMI data. Preserve the published archive unchanged and
write any generated results elsewhere. Cross-platform floating-point and file
format differences can affect exact reproduction hashes.

## License, attribution and scope

The synthetic records and included fitted parameters are released under
Creative Commons Attribution 4.0 International (CC BY 4.0). Cite this dataset
and its exact version using the supplied citation metadata. The separate
software is MIT licensed; the included model in that repository retains
CC BY 4.0. Review dataset_metadata.json for public status and the matching
repository/DOI when supplied. A preview package is not intended for deposit.

The graph structures, annotations, and labels are simulated under documented
assumptions. Aggregate fitting is not proof of external validity. Simulated
sentiment and bot scores are not actual classifications and PageRank-based
influence is not causal influence. This dataset supports controlled experiments,
not real-world population inference or claims about individuals.
