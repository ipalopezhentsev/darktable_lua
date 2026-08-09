# Darktable Film Scanning Plugins

Lua plugins for darktable to automate DSLR film scanning workflow.

## Features

- **AutoCrop** (`auto_crop/`) — Detect film holder edges and auto-crop scanned frames
- **AutoRetouch** (`auto_retouch/`) — Detect dust spots and auto-apply healing brushes

Both use a two-component architecture: Lua plugin (darktable integration) + Python script (image analysis via OpenCV).

## Installation

### 1. Install the Lua Plugins

Copy this directory to your darktable Lua scripts directory:

**Windows:**
```
%LOCALAPPDATA%\darktable\lua\
```

**macOS/Linux:**
```
~/.config/darktable/lua/
```

Enable the scripts in darktable:
1. Open darktable
2. Go to **Settings → Lua Scripts**
3. Enable **AutoCrop** and/or **AutoRetouch**

### 2. Set Up Python Environment

You must have **[uv](https://docs.astral.sh/uv/)** installed and available in path.

#### Create the environment:

Navigate to the plugin directory and run:

```bash
uv sync
```

This reads `pyproject.toml` + `uv.lock`, downloads Python 3.13 if you don't have
it, and creates `.venv/` at the repo root with all required dependencies.

#### Verify the environment:

```bash
uv run python --version
```

The Lua plugins call `.venv`'s interpreter **directly** (resolved by
`common/dt_utils.lua`'s `python_command`), so darktable does not need uv on its
own PATH once `.venv` exists — but if `.venv` is missing, the plugins fall back
to `uv run`, which does.

### 3. Test the Setup

1. Open darktable
2. Select one or more images in lighttable view
3. Run the AutoCrop action (via GUI or keyboard shortcut)
4. Check the console for export progress and Python processing output

## Files

- `auto_crop/auto_crop.lua` - AutoCrop darktable Lua plugin
- `auto_crop/auto_crop.py` - AutoCrop Python image analysis
- `auto_retouch/auto_retouch.lua` - AutoRetouch darktable Lua plugin
- `auto_retouch/detect_dust.py` - Dust detection Python script
- `auto_retouch/dust_detection_spec.md` - Dust detection algorithm specification
- `pyproject.toml` / `uv.lock` - Shared Python environment specification (uv)
- `CLAUDE.md` - Developer documentation

## Usage

### From darktable GUI

1. Select images in lighttable
2. Go to **Image → AutoCrop** (or use configured keyboard shortcut)
3. Images export to `%TEMP%\darktable_autocrop_[timestamp]\`
4. Python script processes the exported images

### Customization

Edit `process_images.py` to add your custom image processing logic. The script receives the export directory path as an argument.

## Python Environment

The `.venv` environment includes:
- Python 3.13
- Pillow (image processing)
- NumPy / SciPy (numerical operations)
- OpenCV (computer vision)
- scikit-learn / scikit-image (ML postfilter + image analysis)
- cma (calibration optimizer)
- markdown, tkinterweb (calibration report viewer)

> **Why Python 3.13 and not 3.14:** 3.14 is the first CPython to bundle Tcl/Tk 9,
> and `tkinterweb`'s Tkhtml widget — the calibration UI's HTML report pane — is a
> C extension built only for Tcl/Tk 8.6. No Tk 9 build exists upstream, and Tk has
> no other HTML widget that renders tables. Nothing in this project needs 3.14, so
> the pin buys a working report pane for free. (The pane degrades to a monospace
> text view rather than crashing if Tkhtml is ever unavailable.)

To add a dependency (updates `pyproject.toml`, `uv.lock` and `.venv` together):

```bash
uv add package-name
```

## Updating

### Update the Python environment:

```bash
uv sync
```

To pull in newer versions of the pinned dependencies, `uv lock --upgrade` first.

### Reload Lua script in darktable:

1. Go to **Settings → Lua Scripts**
2. Disable and re-enable **AutoCrop**

Or restart darktable.

## Troubleshooting

### "uv: command not found"

Ensure uv is in your system PATH (`winget install astral-sh.uv` on Windows, or
see the [uv install docs](https://docs.astral.sh/uv/getting-started/installation/)).
This only matters for `uv sync` / `uv run` — once `.venv` exists the plugins call
its interpreter by path.

### "Python script not found"

Ensure Python scripts are in the same directory as their Lua plugins:
```
%LOCALAPPDATA%\darktable\lua\ilya\auto_crop\
%LOCALAPPDATA%\darktable\lua\ilya\auto_retouch\
```

### "Python script not found" / plugin can't start Python

The `.venv` is missing. Create it from the repo root:
```bash
uv sync
```

### Script not appearing in darktable

1. Check the Lua script is in the correct directory
2. Check for errors in darktable console (View → Console)
3. Ensure darktable API version is 7.0.0+ (darktable 4.x or later)

## License

GPL-3.0 or later (same as darktable)

## Author

Ilya Palopezhentsev
