## Python Environment

- Managed by **uv** — `pyproject.toml` declares the dependencies, `uv.lock` pins
  them, and the environment lives in `.venv/` at the repo root
- Setup / update: `uv sync` (creates `.venv`, downloads the interpreter if
  needed, installs the locked versions)
- Dependencies: Python 3.13, OpenCV, NumPy, SciPy, Pillow, scikit-learn,
  scikit-image, cma, markdown, tkinterweb
- **The 3.13 pin is deliberate — do not bump to 3.14+ casually.** 3.14 bundles
  Tcl/Tk 9, and no **prebuilt** Tkhtml binary for Tcl/Tk 9 is published — the
  calibration UI's HTML report pane would fall back to plain monospace text, and
  no other Tk HTML widget renders tables.
  - The *wrapper* does support Tcl 9 (tkinterweb ≥ 4.5, and its loader looks for
    `libTkhtml3.0-TclTk9.<dll|dylib|so>`); what is missing is the compiled
    widget. Verified 2026-08-09 against `tkinterweb-tkhtml` **2.1.1** (latest,
    Feb 2026): every wheel — win32/win_amd64/macos/manylinux — ships only the
    Tcl/Tk 8 `libTkhtml3.0.*`. A 3.14 venv dies with
    `OSError: No Tkhtml versions could be found for Tcl/Tk 9`.
  - **RECHECK when `tkinterweb-tkhtml` releases past 2.1.1.** The one thing that
    matters is whether a wheel contains a `-TclTk9` binary:
    `python -c "import io,json,urllib.request,zipfile; d=json.load(urllib.request.urlopen('https://pypi.org/pypi/tkinterweb-tkhtml/json')); u=[f['url'] for f in d['releases'][d['info']['version']] if f['filename'].endswith('any.whl')][0]; print(d['info']['version'], [n for n in zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(u).read())).namelist() if 'libTkhtml' in n])"`
    If a `-TclTk9` name appears, 3.14 is unblocked — bump the pin and eyeball the
    report pane. (Compiling Tkhtml against Tcl 9 yourself via upstream's
    `compile.py --install` also works, but needs a C toolchain + Tcl 9 headers.)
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
