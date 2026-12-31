# FERMI-SG — synthetic social graph generation and research tools

This repository accompanies the FERMI-inspired synthetic social graph dataset
(FERMI-SG). It is designed for graph modelling, controlled simulation, and
evaluation on known synthetic ground truth. The released dataset is a separate
archive; no original FERMI CSV records or live social-media service are required.

The generator offers four scenarios: star, branching, branching_dag and
community_dag. Matched scenario experiments share simulated populations and event
schedules while varying network structure. The included aggregate-informed
account model is the exact parameter file used in the corresponding release.
These are editable research defaults, not claims about the true social-media
population. The account model uses aggregate reference statistics; all generated
entities, events and ground-truth labels are synthetic.

## Installation

Use Python 3.12 (tested) and the pinned dependencies. From the repository directory,
create a virtual environment if necessary:

```bash
python -m venv ../fermi_sg_env
```

Activate it using `..\fermi_sg_env\Scripts\Activate.ps1` on Windows PowerShell, or
`source ../fermi_sg_env/bin/activate` on Linux/macOS, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

An existing PyCharm environment can be used instead. All commands below run
from the repository root. Write generated results outside the archived source
and dataset directories.

## Generate a new graph

```bash
python -B generate_graph.py --scenario community_dag --out ../generated_graph --no-figures
```

The generated directory contains canonical graph JSON, post and edge CSVs,
synthetic account and post truth tables, cascade and account-interaction tables,
generation configuration, diagnostics and SHA-256 manifest. The command runs
structural verification automatically. To verify again:

```bash
python -B validate_release.py ../generated_graph
```

## Change the research parameters

```bash
python -B generate_graph.py --scenario community_dag --n-posts 3000 --n-accounts 1500 --n-cascades 30 --seed 420 --community-affinity 5 --secondary-probability 0.25 --out ../custom_graph --no-figures
```

Use `python -B generate_graph.py --help` for direct overrides. You can also copy
and edit a JSON configuration in `config/scenarios/`, then use `run.py`:

```bash
python -B run.py --config config/scenarios/branching_dag.json --account-model models/account_model.json --out ../custom_branching --no-figures
```

Pass `--illustrative` to generate_graph.py to use the illustrative population
instead of the shipped model (required when using an illustrative preview).
Copy the default model outside the repository before editing it and supply its
path with `--account-model`; the generator validates its structure. For a
modified model, use a fresh scenario configuration without a previous
population_model digest. If researchers possess their own authorized reference
data, the optional profiling and fitting scripts can construct new aggregate
models; those steps are not needed to use the public release.

## Reproduce a released graph

Download and extract the matching dataset into a sibling directory called
FERMI-SG-dataset. For the final aggregate-informed dataset, for example:

```bash
python -B run.py --config ../FERMI-SG-dataset/graphs/small/2026/community_dag/config.json --account-model models/account_model.json --out ../reproduced_graph --no-figures
```

The saved configuration, model and seed are release-specific. Pinned dependencies
support reproduction, but Python patch versions, operating systems, floating-point
implementations and figure rendering may cause byte-level differences. The
published archive is the authoritative frozen dataset; compare graph structure
and scientific metrics as well as file integrity rather than assuming
cross-platform byte identity.

## Research tasks

Evaluate the three supplied baselines on a newly generated graph:

```bash
python -B run_benchmarks.py --release ../generated_graph --out ../generated_benchmark
```

The tools support retrospective community recovery, chronological primary-parent
prediction and future primary-cascade reach. The dataset includes separate feature
and label views for these tasks. Follow its README and data dictionaries; do not
use future labels or full-graph information as predictors for temporal tasks.
Do not place matched graphs in different training and test partitions.
`run_experiments.py`, `run_scenarios.py` and `build_dataset.py` support extending
the study across graph sizes, seeds and scenarios; inspect their --help options.
The collection builder creates a new internal candidate, not an automatic public
release. Model-informed oracle results are privileged comparisons, not deployable
baselines or evidence of real-world predictive validity.

## Verify the published packages

From the unmodified code directory:

```bash
python -B verify_public_release.py --code . --dataset ../FERMI-SG-dataset --manifest-only
python -B verify_public_release.py --code . --dataset ../FERMI-SG-dataset
python -B -m unittest discover -s tests -v
```

The first command checks inventories, file hashes, paired provenance and graph
indexes; the second additionally revalidates every graph and recomputes task
views. It takes longer for the complete collection. The third runs regression
tests. Exact snapshot verification expects an untouched release directory;
do not add working outputs, caches or modified files to it. Local .git internals
are excluded from the software manifest. Use -B to avoid Python cache files.
The repository includes .gitattributes to preserve release bytes across Git
checkouts. Do not normalize line endings in the frozen release.

## Project structure

| Path | Purpose |
|---|---|
| generate_graph.py | Simple configurable generator CLI |
| run.py / fermi_sg/ | Generation, enrichment and graph analysis |
| config/ | Scenario presets and experimental design |
| models/ | Default fitted parameter file, when aggregate-informed |
| metadata/ | JSON Schema and data/experiment/task dictionaries |
| run_benchmarks.py | Benchmark implementation and result generation |
| build_dataset.py | Create a new internal multi-graph collection |
| validate_release.py / verify_public_release.py | Graph and paired release validation |
| tests/ | Automated regression tests |
| CITATION.cff / software_metadata.json | Citation, version and provenance |
| LICENSE / MODEL_LICENSE.md | Separate software and model licensing |

Certain preserved internal-generation templates and fields still describe the
original review stage. Those are historical, not a restriction on the confirmed
public release. The released dataset and model metadata establish the public
scope. A preview package, if used, is explicitly not for publication.

## License, citation and limitations

Version 0.1.0 software is licensed under MIT; the fitted model parameters are
separately licensed under CC BY 4.0 (MODEL_LICENSE.md). The matching dataset is
also CC BY 4.0. Cite both using the citation files and version-specific archive
metadata. The public metadata records contributors, funding and repository/DOI
identifiers when supplied. This software generates controlled synthetic networks,
not real social-media records, causal influence estimates or validated
real-world user classifications.
