# Contributing to KOH-GPJax

These expectations apply to work by humans and coding agents. The PR author is
responsible for reviewing the full diff and verifying the results.

## Getting started

1. Fork [KOH-GPJax](https://github.com/jamesbriant/KOH-GPJax/fork) on your own
   GitHub account. Clone your fork and create a task branch from current
   upstream `main`.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and set
   up the locked environment from the repository root.

   ```bash
   uv sync --locked --python 3.12 --group test --group lint
   ```

3. Use the supported stack in [pyproject.toml](pyproject.toml). CI tests Python
   3.11 and 3.12, GPJax 0.11.2 through 0.12.2 as listed in the matrix, and JAX
   and JAXlib versions from 0.5 up to 0.7 (exclusive). The lockfile records the
   reproducible default environment.
4. If using a coding agent, run it in your fork checkout and tell it to read
   this guide. Keep upstream administrative and release credentials outside the
   agent's environment.

## Pre-commit checks

From the repository root, install the hook in every new clone before your first
commit. For an agent, run this setup in the checkout and environment where it
will commit, with `uv` available on its PATH.

```bash
uv run --locked --group lint pre-commit install
```

The hook uses the repository's [.pre-commit-config.yaml](.pre-commit-config.yaml)
and locked Ruff version. It checks staged Python files in `kohgpjax/` and
`tests/` for lint and formatting errors. Fix and restage any failures before
committing. Keep the hook enabled for human and agent commits and report setup
failures before committing.

To run the same checks across all tracked files, use
`uv run --locked --group lint pre-commit run --all-files`.

## Changes and evidence

- Keep each PR focused. Discuss substantial changes to the statistical model,
  public API, or supported dependencies with the maintainer before implementing
  them. Include dependency metadata, the lockfile, and CI coverage together
  when changing the supported package range.
- Add a regression test for a bug fix and tests for new behavior. Preserve
  supported behavior and update affected documentation and examples.
- For changes to calibration, kernels, fitting, or prediction, describe the
  expected scientific behavior. Where relevant, record the inputs, seed, dtype,
  tolerances, and expected output. Check eager and JIT results when both are
  supported. Explain the source of any updated reference values and why any
  tolerance changes are justified.
- Use public example data or synthetic data. Keep unpublished datasets,
  credentials, local environments, and generated output out of commits.

## Checks before review

For changes to Python, tests, or dependencies, run the locked suite and Ruff
from the repository root.

```bash
uv run --locked --group test pytest --cov --cov-report=xml -q
uv run --locked --group lint ruff check kohgpjax tests
uv run --locked --group lint ruff format --check kohgpjax tests
```

For documentation changes, run the strict build. For changes to examples or
the behavior they illustrate, also run the affected examples with their data
and record the result. The basics example can be run headlessly from its own
directory.

```bash
uv run --locked --group docs properdocs build --strict
(cd examples && MPLBACKEND=Agg uv run --locked --group docs python basics.py)
```

Before a PR is accepted:

- The GitHub **Documentation** check (`docs`) must pass on the latest revision.
- Where the **Tests** workflow runs, both locked-environment jobs and all four
  fresh GPJax compatibility jobs must pass. The locked Python 3.12 job enforces
  the configured 70% coverage threshold. It also runs the same pre-commit checks
  across all tracked files. GitHub skips this workflow on Markdown-only PRs.
- The PR must include the results of applicable local checks. Report any
  checks that could not be run and why. The maintainer decides whether the
  available evidence is sufficient before merging.
- A maintainer reviews the latest revision of contributor PRs and resolves
  all review conversations before merging. Maintainer-authored PRs still go
  through a PR and pass the applicable checks.

## Pull request format

Push your task branch to your fork and open a PR against upstream `main`. Use
a short, specific title and include these sections in the description.

- **Purpose** — What problem does the PR address? Link the issue if one exists.
- **Changes** — What changed? Describe any effect on the public API, numerical
  results, supported versions, or the reproducibility of existing work.
- **Verification** — List the exact commands, environments, and results. Include
  a reproducer or before-and-after results where relevant, and disclose any
  skipped checks.
- **AI assistance** — If an agent materially contributed, say where and how you
  verified its work.

Open a draft if the scope or evidence is still under discussion. Request review
when the applicable checks pass and the diff is ready. The maintainer handles
merging and releases.
