# Eco Impact agent instructions

Read [`README.md`](README.md) for what the filter, the weekly registry and the
`cail-eco` package do.

## Check the weekly registry and dependencies with every change

The weekly registry job runs `pip-audit` before it builds. One new advisory
against a pinned package, even a development-only one, stops the registry from
updating. A failed run opens an issue labelled `eco-registry-failure`, which
closes when the job next passes. With every change to this repository:

1. **Check the last weekly run.** If it failed, find out why and fix it, or tell
   the person you are working for.

   ```bash
   gh run list --workflow weekly-registry.yml --limit 3
   ```

2. **Audit the dependencies**, even if you did not touch them.

   ```bash
   .venv/bin/python -m pip_audit -r requirements-dev.lock
   (cd packages/cail-eco && bun audit --audit-level high)
   ```

3. **If the Python audit fails, upgrade only the packages it names.** Do not
   ignore the advisory or remove the audit step. Regenerate the lock file rather
   than editing it by hand, then repeat the audit and run the tests.

   ```bash
   uv pip compile --generate-hashes --python-version 3.11 \
     --upgrade-package <name> requirements-dev.in -o requirements-dev.lock
   ```

   For a package pinned in `requirements-dev.in`, change the pin there first.

4. **After merging a fix for a failed weekly run, re-run the job** and confirm
   that it passes. A run that finds no changes makes no commit to `registry`.

   ```bash
   gh workflow run weekly-registry.yml --ref main
   ```

`main` is protected: changes go through a pull request with `pytest` passing.
