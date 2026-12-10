# Notes for coding agents

## Where things go

- `docs/` is user-facing documentation only: the Sphinx sources in
  `docs/source/` plus the doc build tooling (`docs/README.md` explains the
  build, `docs/CONTRIBUTING-docs.md` the madspace API doc conventions).
- `dev/` holds developer documentation, whether a human or an agent wrote it:
  - `dev/plans/` — proposals and implementation plans, finished or not.
  - `dev/notes/` — design records, status notes and validation studies that
    explain why the code is what it is.
  Put new plans and design notes there, never in `docs/`. Code comments that
  cite a note use its path (e.g. `dev/notes/madspin_sequential_plan.md`), so
  update those references when a note is moved or renamed.
- `pyamplicol/` is a self-contained package with its own `docs/` (user and
  development pages); its user pages are copied into the Sphinx build.

## Building

- madspace: `python madspace/install.py --source -y`, then put
  `madspace/install` on `PYTHONPATH`. A plain `-y` installs the PyPI wheel,
  which does not track the working tree.
- pyamplicol: `install pyamplicol` from the MadGraph7 prompt, or
  `pyamplicol/install.py`.

`dev/`, `AGENTS.md` and `CLAUDE.md` are `export-ignore` in `.gitattributes`,
so release tarballs (`bin/create_release.py`, via `git archive`) leave them out.
