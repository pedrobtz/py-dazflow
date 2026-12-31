# CLAUDE.md

<!-- markdownlint-disable-next-line MD013 -->
This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`dazflow` is a Python library and command-line tool for the workflow
around a time-series model: import, clean, explore, build candidates,
select, forecast, diagnose, adjust and report. Each step returns its
numbers together with tables, figures and findings ready for a model
document. The statistics come from statsmodels, arch, scipy and the other
packages in the design's §12. `dazflow` adds the shared data object,
configuration, gates, run record and house-style rendering. It does not
generate scenarios, ship deep-learning models in core, choose the final
model on its own, or contain a language model.

## Shared conventions

<!-- r-skills: shared-rules -->

The shared rules come from the [r-skills](https://github.com/pedrobtz/r-skills)
plugin's `rules/`, loaded at session start because of the marker above: the
common part and the Python part. Never copy them here. Where this file and a
shared rule disagree, this file wins. Cloud sessions run without them.

## Where things are decided

- `.agents/design.md` is the single source of truth for what the package
  is and why: scope, steps, extension interfaces, packages, decisions
  (§14) and open questions (§17). A decision changes the design, with a
  dated one-line reason. It was adopted from RFC 0079 in
  `pedrobtz/packages`, which becomes a pointer here.
- `.agents/roadmap.md` owns the order of work: stages, exit criteria, CI
  tiers and issue links. Each stage is a sub-issue of `v0.1.0`, closed by
  one pull request titled like the stage, with `Closes #<n>`.

## Current state

Empty repository as of 2026-11-25: the design, this file and an
unexecuted Get started page.

2026-11-25, Stage 0: an installable, empty `dazflow` (`0.1.0.dev0`) with
`pyproject.toml`, `uv.lock`, one test and the CI workflow. No library code
yet.

2026-11-25, Stage 1: `src/dazflow/core/` (Dataset, Config, Check, Gate,
Override, Finding, StepResult, Registry, errors) and `dazflow.testing`.

2026-11-25, Stage 2: `core/artefact.py` (Table, Figure, Source,
ArtefactIds) and `src/dazflow/render/` (style, renderers, Section,
Document).

2026-11-25, Stage 3: `src/dazflow/transforms/`, `src/dazflow/readers/` and
`src/dazflow/steps/` with `ingest`.

2026-11-25, Stage 4: `src/dazflow/checks/` (seven checks on pointblank)
and `steps/clean.py`.

2026-11-25, Stage 5: `steps/explore.py` (profile, unit-root tests read
into an order of integration, lag search, HAC screen, sign gate).

2026-11-25, Stage 6: `src/dazflow/pipeline/`, `src/dazflow/project/`,
`src/dazflow/cli/` (the `dazflow` command) and `examples/loss-rate`.

2026-11-25, Stage 7: `src/dazflow/models/` (seven forms, `Forecast`,
`ModelRecord`, `refit`), `src/dazflow/evaluation/` (splitters, metrics,
rolling-origin `evaluate`) and `dazflow.testing.ModelContract`.

2026-11-25, Stage 8: `steps/build.py`, `steps/select.py`,
`models/_design.py` (`Design`), the build and select adapters, and
`project.yaml: seed` passed to the steps. The default pipeline ends at
select.

2026-11-25, Stage 9: `steps/forecast.py`, `readers/_scenarios.py` (the
scenario reader select and forecast share) and the forecast adapter. The
default pipeline ends at forecast.

2026-11-25, Stage 10: `steps/diagnose.py` and the diagnose adapter. The
default pipeline ends at diagnose.

2026-11-26, Stage 11: `steps/report.py`, `pipeline/_replay.py`,
`Project.replay` and `dazflow replay`. The default pipeline ends at report,
every 0.1.0 step.

2026-11-26, Stage 12: the documentation site (`docs/great-docs.yml`,
`docs/user_guide/`, `.github/workflows/docs.yml`), deployed to
<https://pedrobtz.github.io/py-dazflow/>.

2026-11-26, Stage 13: `.agents/assurance.md`, mutation testing (mutmut,
`.github/workflows/mutation.yml`, weekly), hypothesis profiles, the
malformed-CSV tests and the step figures' SVG snapshots.

2026-11-26, Stage 14: the full profile green; model forms hold drivers
row-major (D47), the coverage floor is 98% and replay across machines is
measured, not promised (#44).

2026-11-26, Stage 15: version 0.1.0, the 0.1.0 changelog and
`.github/workflows/release.yml` (PyPI on a `v*` tag, TestPyPI on a manual
dispatch, both by trusted publishing).

## Versions and dependents

`v0.1.0` issue: see the roadmap header. Dependents: none.

## Commands

```sh
uv sync --all-extras          # install, with the dev group and every extra
uv run pytest                 # tests, in random order (seed in the header)
uv run pytest -n auto         # the same in parallel, as the quick job runs them
uv run pytest -p no:randomly  # tests in file order
uv run pytest --randomly-seed=<seed>   # replay a CI order
uv run pytest -n auto --cov=dazflow --cov-fail-under=98   # as the quick job runs them
uv run ruff check .           # lint
uv run ruff format .          # format (CI runs `ruff format --check .`)
uv build                      # sdist and wheel into dist/
uv run twine check --strict dist/*
uv add '<pkg>>=<lowest>'      # a core dependency; then commit uv.lock
uv add --optional <extra> '<pkg>>=<lowest>'   # a package in an extra
uv add --dev '<pkg>>=<lowest>'                # a dev-group tool
uv run --resolution lowest-direct --isolated --all-extras --python 3.12 pytest
uv run --all-extras mutmut run   # mutation testing (slow; [tool.mutmut]); then `mutmut results`
HYPOTHESIS_PROFILE=full uv run pytest   # ten times the hypothesis examples, as the full profile
uv run --python 3.13 --with great-docs==0.18.0 great-docs build    # site into docs/_site
uv run --python 3.13 --with great-docs==0.18.0 great-docs preview  # serve it locally
```

The site build needs Quarto 1.11.9 on `PATH` (the `Docs` workflow installs
it; Positron ships one under `Contents/Resources/app/quarto/bin`).

A new dependency's lower bound is the oldest release that installs on
Python 3.12 and passes the lowest-direct run above (design D15).
`uv.lock` is committed and CI runs with `--frozen`, so relock (`uv lock`)
whenever `pyproject.toml` changes.

Lint and pytest come from the shared `tests.yml` of
[`py-actions`](https://github.com/pedrobtz/py-actions).
CI (`.github/workflows/ci.yml`): pull requests run `quick` (lint, then
pytest with every extra and coverage on Ubuntu / 3.13); pushes to `main`,
manual runs and pull requests labelled `full-ci` run `full` (the matrix,
lowest direct dependencies, core only, package). Its `changes` job skips
every other job when a pull request touches only `*.md` files or
`.agents/`.

## Architecture

To be written as stages land; see `.agents/design.md` §4 for the layers
(core, components, steps, pipeline, front ends) and the package layout.

- `core/_model.py`: `DazflowModel`, the frozen pydantic base that turns
  `ValidationError` into the model's `DazflowError` subclass. New core
  objects subclass it and set `_error` and `_hint`.
- `core/artefact.py`: `Table`, `Figure` and `Source` are data, with no
  third-party object (D23); `ArtefactIds` numbers a step's artefacts by
  declaration (D21). Never renumber a declared artefact.
- `render/`: `style.py` (`Style`, `load_style`), `format.py` (every
  renderer writes cell, finding, caption and source text through it),
  `_tables.py` (great-tables HTML, Markdown), `_figures.py` (matplotlib,
  inside `matplotlib.style.context`; SVG settings fixed in code),
  `_docx.py` (python-docx), `renderers.py` (the `renderers` registry,
  `render`, `write`). `dz.render` is imported lazily.
- `transforms/`: `_base.py` (protocol, registry, text form, `forward`,
  `inverse`, `apply`), `_builtin.py` (the seven transforms). A chain is
  recorded as resolved text in `SeriesMeta.transforms`; inverting needs
  that text and the untransformed history (D27).
- `readers/`: `_base.py` (`ReadSpec`, `read`, `from_frame`, the date to
  period rules, `require` for optional imports), `_builtin.py` (csv,
  excel, parquet). Import an extra's package inside `read`, never at
  module level, or `import dazflow` fails in the core job.
- `steps/`: `registry` and one module per step with `Config`, `Result`,
  `run` and its `IDS` (`ArtefactIds`). Steps import components, never
  each other. A result's `dataset` is excluded from `to_dict()` (D26).
- `checks/`: `_base.py` (`QualityCheck` protocol, `CheckConfig`
  thresholds, `Context`, `Units`, `Outcome`, `evaluate`, which builds one
  pointblank validation per check and series), `_builtin.py` (the seven
  checks and `outlier_scores`). Import pointblank and statsmodels inside
  functions: `import dazflow` must stay light. A check never changes the
  data; `steps/clean.py` holds the treatments and their log.
- `steps/explore.py`: the statistics are public functions in the step
  module (`profile`, `unit_root`, `integration_order`, `lag_search`,
  `screen`), with the readings `says_stationary` and `driver_checks` kept
  pure so thresholds are tested on one number: reruns of arch and
  statsmodels differ in the last bits. Import arch and statsmodels inside
  functions. Catch arch's `InfeasibleTestException` by name (it is not a
  `ValueError` in arch 7.0), never a bare `Exception`: under pytest's
  `-W error` a warning would turn into a missing test.
- `pipeline/`: `_adapters.py` (`StepInputs`, the `adapters` registry,
  `default_adapter`, the ingest and clean adapters, `InputRecord`),
  `_pipeline.py` (`Pipeline`, `Run`), `_record.py` (`RunRecord`, schema
  version 1, `environment()`). A new step joins by being in
  `dazflow.steps.registry` and, if `run(dataset, config)` does not fit,
  registering an adapter with `@register_adapter("<step>")` (D32). The
  pipeline and `Project.run()` write nothing; only `Project.write()` does.
- `project/`: `_folder.py` (`ProjectConfig`, `Project`, `init`, `load`),
  `_datasets.py` (dataset CSV plus `<step>.schema.json`, fingerprint
  checked on read), `_commented.py` (`commented_yaml`), `example/series.csv`
  (the data `init` copies). `examples/loss-rate` must equal what `init`
  writes (`tests/cli/test_init.py`): after changing a default or a field
  description, regenerate it with `rm -rf examples/loss-rate && uv run
  dazflow init examples/loss-rate`.
- `cli/`: typer, built on import; each registered step gets a command.
  Commands catch `DazflowError` (message to stderr, exit 1); a failed gate
  is exit 2.
- `models/`: `_base.py` (`Model`/`Fitted` protocols, `registry`,
  `register`, `ModelForm` and `FittedModel` base classes, `Forecast`,
  `ModelSpec`, `ModelRecord`, `refit`), `_builtin.py` (the seven forms).
  Import statsmodels and scipy inside `_fit`/`_predict`. A form's `drivers`
  attribute says whether it takes `X`. Residuals are `y - fitted` for every
  form. Optimised forms pass `start_params=_round_start(model.start_params)`
  (D36), or a refit is not repeatable to 1e-10. A new form's test belongs
  in `tests/models/test_wrappers.py` (equality with the direct call) and in
  `BUILT_INS` of `tests/models/test_contract.py`. `_check_X` hands every
  form row-major drivers: statsmodels' likelihood depends on the exog's
  strides, so a direct call compared with a wrapper gets `layout(X, "C")`
  (D47).
- `evaluation/`: `_base.py` (splitters, metrics, `Fold`), `_rolling.py`
  (`evaluate`, `Evaluation`). Shared by select and segment; steps import
  it, never each other.
- `models/_design.py`: `Design` builds a candidate's target and drivers
  from the series in levels (chains, lags, `trend`, sample). Build fits
  through `Design.frames` and select evaluates and forecasts through the
  same function and `Design.future`; never build the matrices another way,
  or `models.refit`'s fingerprint check fails.
- `steps/build.py` and `steps/select.py` take the series in levels (the
  dataset explore received), not explore's transformed dataset; their
  adapters find it by fingerprint (`StepInputs.dataset_with`). Neither
  returns a dataset, so the latest dataset stays explore's. A candidate's
  id is `<form>:<driver>+<driver>` (the form key for a benchmark), and its
  checks are overridden as `<candidate>/<check>`. Select's numbers repeat
  to about 1e-15 between runs (statsmodels' intervals move by an ulp), its
  choice and confidence set exactly: compare results with a tolerance.
- `steps/forecast.py` takes the levels and select's result; its scenarios
  are select's (`dataset.scenarios`, else `select.config.scenarios`, read
  by `readers.read_scenarios`; the adapter reads the file from the project
  folder). Anchoring is on the model's scale, reversion on the target's;
  `back_transform` picks the correction by the chain (D41). Simulated
  corrections use `numpy.random.default_rng(seed)`, the same draws for
  every scenario; keep test draws small, as a chain with a nonlinear lag
  inverts each path separately.
- `steps/diagnose.py` takes the levels and select's result (and forecast's,
  for the sensitivity horizon). Regression-based tests (Breusch-Godfrey,
  Breusch-Pagan, White, RESET, CUSUM, Chow, rolling) run on a statsmodels
  OLS of `design.frames(levels)` and apply to the `ols` form only; any other
  form records them as not applicable with a reason, outside the gate. Call
  statsmodels tests that take `result_object` through `_plain` (0.15 warns
  without it, 0.14 lacks it). P-values repeat between runs only to about
  1e-15: threshold tests straddle by a relative 1e-9 and check the value
  itself on `Diagnostic.check()`. The CUSUM bounds use Brown, Durbin and
  Evans' constants (statsmodels' private bound for 0.10 is wrong).
- `steps/report.py` reads only the run record (a `RunRecord` or its dict):
  the adapter passes `StepInputs.record()`, the record of the steps before
  it. Its `document` and `script` are excluded from `to_dict()`;
  `Project.write` writes them to `reports/document/` with the final
  record's source notes. Report's identifiers are `T10.x`/`S10.x` (§7.10).
- `pipeline/_replay.py`: `replay` reruns from the record (recorded
  configuration, seed and environment) and `compare_records` compares by
  path; `Project.replay` adds the check that `project.yaml` and `config/`
  still equal the record. Floats within `RTOL` 1e-9 (`ATOL` 1e-12), all
  else exactly (D43). Anything a step's result holds must not depend on the
  folder's location or the working directory, or a replay of a copied
  folder fails: `ingest.run(..., root=)` keeps paths as written.
- `tests/models/` and `tests/e2e/` have an `__init__.py` because
  `tests/checks/` already has a `test_contract.py` and `tests/render/` a
  `test_document.py`: without it the basenames collide.
- Never run `uv run --resolution lowest-direct` without restoring
  `uv.lock` afterwards: it rewrites the lock with the lowest versions.
- Tests that need an extra carry `@pytest.mark.extra("<distribution>")`
  (`tests/conftest.py`), which skips only when the distribution is not
  installed, so a broken import fails instead of skipping.
- `core/dataset.py`: `Dataset` is a plain class (pandas frames are not
  pydantic fields); the fingerprint's canonical form is design §5.1.1.
  Changing what it hashes means a new format and new stored hashes.

- The documentation site is `docs/great-docs.yml` (API reference groups),
  `README.md` (home page), `docs/user_guide/*.qmd` and the docstrings (numpy
  parser). A new public name goes into a `reference` group, or
  `tests/test_docs.py` fails. Guide output is pasted from real runs, and
  `tests/test_guide.py` runs every Python block of `get-started.qmd`,
  `writing-a-plugin.qmd` and the README on a copy of `examples/loss-rate`:
  after changing what a step prints or returns, rerun the page and paste
  again (design D45). `.github/workflows/docs.yml` builds the site on pull
  requests and deploys it from `main`.

## Invariants that are easy to break

All are fixed by the design; each breaks a promise the package makes.

- **Steps are pure.** A step's `run()` prints nothing and writes no
  files. Otherwise steps cannot run in memory, and the command line and
  a later MCP server would show different behaviour.
- **Steps never import each other.** Shared logic goes into a component
  (`evaluation/`, `models/`, `transforms/`). One step import makes the
  pipeline order fixed and steps no longer usable alone.
- **No third-party object crosses a step boundary.** Only `Dataset` and
  `StepResult` types pass between steps. A leaked statsmodels result ties
  every later step to that library.
- **Every threshold is configuration.** A constant in code cannot be
  overridden, recorded or replayed.
- **Fitted models are never pickled.** Store specification, parameters,
  covariance and the data fingerprint; replay and version loading refit
  and compare.
- **Findings are templates filled with numbers.** No generated text, and
  no language model anywhere in the library.
- **Artefact identifiers are stable.** `T<step>.<n>` and `F<step>.<n>`
  must survive reruns; renumbering breaks cross-references in documents
  already written.

## Testing

The design's §13 lists the oracles each result needs, and a public
contract suite, `dazflow.testing`, that every component passes. Tests live
under `tests/<package>/`. `tests/core/test_fingerprint.py` holds stored
SHA-256 values that every full-profile leg must reproduce.

`.agents/assurance.md` names the oracle test of every boundary, object and
threshold (design D46); a new one gets a row, or a `gap #<issue>` row with
an issue labelled `gap`. Hypothesis reads `HYPOTHESIS_PROFILE` (`quick`,
the default; `full` in the full profile; `mutation`), set in
`tests/conftest.py`. mutmut (`[tool.mutmut]` in `pyproject.toml`) mutates
`core/`, `transforms/` and `evaluation/` against their own test folders;
it skips decorated functions, so arithmetic that must be mutated lives in a
plain function the property calls (`core/gate.py`).

Rendering snapshots live in `tests/render/__snapshots__/` and must match
on every full-profile leg, lowest-direct included. Markdown is compared
exactly, HTML as a normalised tree and SVG with a tolerance
(`tests/render/snapshot_helpers.py`, D25). The step figures'
snapshots (`tests/render/test_step_figures.py`) are drawn from the example
project's run, so a change to a step's figure or to the example changes
them. Regenerate with
`uv run pytest tests/render --snapshot-update`, then check the
lowest-direct run still passes before committing.

## Continuous integration

See "Commands" above. The full profile's `package` job also installs the
built wheel into a clean environment and runs `dazflow validate`,
`dazflow run`, `dazflow report`, `dazflow replay` and the generated
`reports/document/replay.py` on a copy of `examples/loss-rate`; a non-zero
exit or a record whose status is not `passed` fails the job. The quick job
runs pytest with `-n auto` (pytest-xdist).
