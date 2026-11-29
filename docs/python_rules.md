## Python Environment

- Managed by **uv** — `pyproject.toml` declares the dependencies, `uv.lock` pins
  them, and the environment lives in `.venv/` at the repo root
- Setup / update: `uv sync` (creates `.venv`, downloads the interpreter if
  needed, installs the locked versions)
- Dependencies: Python 3.14, OpenCV, NumPy, SciPy, Pillow, scikit-learn,
  scikit-image, cma, markdown, PySide6
- OPTIONAL dependency group `nn` (torch + torchvision, CUDA builds from
  PyTorch's own index via `[tool.uv.sources]`, cu130): `uv sync --group nn`.
  Only auto_negadoctor's NN inversion mode needs it; import torch LAZILY (never at
  the top of a module the analytical path / darktable actions import). A plain
  `uv sync` is exact and REMOVES the group again — re-run with `--group nn`.
- **GUI toolkit = PySide6 (Qt 6)** for every debug UI and the calibration manager
  (ported from tkinter 2026-11-29). Do not add tkinter code back.
- **Python 3.14** (`requires-python = ">=3.14,<3.15"` + `.python-version`).
  Bumped from 3.13 on 2026-11-29 once the Qt port removed the Tk-9 blocker;
  negadoctor params + dust spots were verified byte-identical vs 3.13 and every
  test/smoke passed. **Bumping again:** capture analysis outputs on the old
  version, `uv sync` on the new one, diff (they must match), run the tests +
  both UI smokes. 3.15 (rc1 as of 2026-11-29) resolves only with a PRE-RELEASE
  scikit-image — wait for both to be final.
- Run anything in the environment with `uv run python <script>` from the repo
  root — no activation needed. The Lua side calls `.venv`'s interpreter directly
  (`common/dt_utils.lua`'s `python_command`), so darktable does not need uv on
  its PATH once `.venv` exists.

## Python Usage Rules

- New Python dependencies go in `pyproject.toml` — add with
  `uv add <package>` (which updates `pyproject.toml` + `uv.lock` + `.venv` in one
  step). Never `pip install` into `.venv` by hand: it leaves the lock file lying.

## Resolution independence (image-analysis code)

The analysis scripts run on darktable exports whose pixel size is a free knob
(e.g. `EXPORT_MAX_WIDTH` in the Lua side). Detection MUST behave the same
regardless of that size — a constant tied to the absolute export resolution is
a bug (it silently changes detection when the export width changes).

- Express every size-dependent threshold as a **fraction of the frame
  dimension** — a `*_FRAC` constant turned into pixels at the use site with
  `int(round(w * SOME_FRAC))` (add a `max(1, …)` floor where a count of zero
  would be degenerate, e.g. a stride). `auto_negadoctor.py` follows this for
  all of them; there is NO reference resolution. A raw pixel literal compared
  against image coordinates is a bug.
- Coordinates persisted for later comparison (annotations, fixtures) must be
  **normalized** ([0,1] fractions of the frame), not pixels — so they stay
  valid across export resolutions. Convert at the I/O boundary.
- auto_negadoctor guards this with `tests/test_resolution_invariance.py`: it
  runs the detectors at width W and an exact 2x copy and asserts the outputs
  scale ~2x. Run it (and extend the analogous pattern) when adding detection
  logic. NOTE: `auto_crop` and `auto_retouch` predate this convention and may
  still hold absolute-pixel constants — apply the same rule when touching them.
