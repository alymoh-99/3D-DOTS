# 3D DOTS â€” terminal commands & publishing guide

This is the complete command reference for running, testing, packaging, uploading
to GitHub, and making the library downloadable/installable by other people.

Replace these placeholders before running:

```text
<USER>       your GitHub username or organization
<REPO>       3d-dots
<VERSION>    0.1.0
```

The distribution name is `3d-dots`; the import package is `threeddots`.

---

## 1. Terminal commands for local use

### Windows PowerShell

```powershell
cd C:\path\to\liberary
py -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -e ".[test]"

pytest -q
ruff check src tests examples
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### macOS / Linux

```bash
cd /path/to/liberary
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[test]"

pytest -q
ruff check src tests examples
```

### `uv`

```bash
uv venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
uv pip install -e ".[test]"
uv run pytest -q
```

---

## 2. Run the examples

```bash
# Procedural spacecraft, validates scaling and exports spacecraft_preview.html
python examples/spacecraft_test.py

# Headless / CI:
python examples/spacecraft_test.py --no-live
python examples/spacecraft_test.py --live-seconds 2 --no-open --quality high

# Other examples
python examples/human_wireframe.py
python examples/wave.py
```

Each script writes a companion HTML file named after the Python file, for example
`human_wireframe.py` â†’ `human_wireframe.html`.

---

## 3. CLI commands

After `pip install -e .`, these console commands are available:

```bash
3ddots --help
3ddots run sim.py                  # prompts for high/max
3ddots run sim.py --quality high   # no prompt
3ddots run sim.py --quality max
3ddots watch sim.py                # re-run when sim.py is saved
3ddots watch sim.py --quality high
3ddots-watch sim.py --once         # one run, CI-friendly
3ddots-watch sim.py --open         # open <stem>.html after each run
3ddots-demo                        # built-in orbital-wave demo
3ddots-demo --quality high --frames 60
python -m threeddots               # same as 3ddots-demo
python -m threeddots.cli --help
```

The `high`/`max` prompt displays the CPU/GPU notice before asking. You can
also set the environment variable:

```powershell
$env:THREEDDOTS_QUALITY = "high"
python sim.py
Remove-Item Env:\THREEDDOTS_QUALITY
```

```bash
export THREEDDOTS_QUALITY=high
python sim.py
unset THREEDDOTS_QUALITY
```

---

## 4. Minimal Python usage

```python
import numpy as np
from threeddots import ConnectedModel, export_html, show

points = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
], dtype=float)
edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
part_ids = np.array([0, 0, 1, 1])

model = ConnectedModel.from_arrays(
    points,
    edges,
    part_ids=part_ids,
    quality="high",
)

export_html(model)          # ./<script-stem>.html
export_html(model, "spacecraft_preview.html")
show(model)                 # live Python server; Ctrl+C to stop
```

Callback models:

```python
def model_fn(resolution: float, t: float) -> dict:
    return {
        "points": points,
        "edges": edges,
        "part_ids": part_ids,
    }

model = ConnectedModel.from_callback(
    model_fn,
    frame_count=90,
    fps=30.0,
    quality="high",
)
show(model)
```

---

## 5. Build and inspect the package

```bash
pip install --upgrade build twine
# or: pip install -e ".[publish]"
python -m build
```

This creates:

```text
dist/3d_dots-<VERSION>.tar.gz
dist/3d_dots-<VERSION>-py3-none-any.whl
```

Check both artifacts:

```bash
python -m twine check dist/*
```

Inspect the wheel contents:

```bash
python -m zipfile -l dist/3d_dots-<VERSION>-py3-none-any.whl
```

Install the built wheel into a clean environment:

Windows PowerShell:

```powershell
py -m venv .venv-wheel
.\.venv-wheel\Scripts\Activate.ps1
pip install dist\3d_dots-<VERSION>-py3-none-any.whl
python -c "import threeddots; print(threeddots.__file__)"
```

macOS / Linux:

```bash
python3 -m venv .venv-wheel
source .venv-wheel/bin/activate
pip install dist/3d_dots-<VERSION>-py3-none-any.whl
python -c "import threeddots; print(threeddots.__file__)"
```

Run the test suite once more:

```bash
pytest -q
```

---

## 6. Upload the source to GitHub

### 6.1 Pre-flight checks

```bash
git --version
pytest -q
git status
```

Make sure these files exist:

```text
pyproject.toml
README.md
LICENSE
.gitignore
src/threeddots/
tests/
examples/
```

Update the version in both `pyproject.toml` and
`src/threeddots/__init__.py` (`__version__`) for each release. `VERSION` in this
guide is `0.1.0`.

### 6.2 Initialize the repository

```bash
git init -b main
git add .
git commit -m "Initial release of 3D DOTS"
```

Set Git identity if this machine has not used Git before:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### 6.3 Create the GitHub repository

Using GitHub CLI (recommended):

```bash
gh auth login
gh repo create <USER>/<REPO> --public --source=. --remote=origin --push
```

Or create an empty repository in the GitHub web UI, then:

```bash
git remote add origin https://github.com/<USER>/<REPO>.git
git branch -M main
git push -u origin main
```

Verify:

```bash
git remote -v
git log --oneline -1
```

### 6.4 Repository settings

On GitHub, set:

- **Description:** `3D DOTS: Python point/edge geometry -> interactive part-colored WebGL.`
- **Topics:** `python`, `webgl`, `threejs`, `point-cloud`, `wireframe`, `visualization`, `numpy`, `geometry`.
- **License:** MIT.
- Enable **Issues**.
- Enable **Discussions** if desired.

The generated `*.html` previews are ignored by `.gitignore`. If you want to
include one in the repository for the README, force-add it:

```bash
git add -f spacecraft_preview.html
git commit -m "Add spacecraft preview"
git push
```

(That file is around 1.3 MB. Keeping it out of the repo is usually better; link
to a release asset or a GitHub Pages deploy instead.)

### 6.5 Tag and release

```bash
git tag -a v<VERSION> -m "3D DOTS v<VERSION>"
git push origin v<VERSION>
```

Create a GitHub Release with installable artifacts:

```bash
python -m build
gh release create v<VERSION> dist/* \
  --title "3D DOTS v<VERSION>" \
  --notes "See README.md for quality profiles, part coloring, and surface smoothing."
```

Anyone can now download the wheel/sdist from the release page.

### 6.6 Subsequent updates

```bash
git status
git add .
git commit -m "Describe the change"
git push
```

---

## 7. How other people install from GitHub

### Option A â€” install directly from Git

```bash
pip install "git+https://github.com/<USER>/<REPO>.git"
```

Specific tag/branch:

```bash
pip install "git+https://github.com/<USER>/<REPO>.git@v<VERSION>"
```

With `uv`:

```bash
uv add "git+https://github.com/<USER>/<REPO>.git"
```

### Option B â€” download the ZIP from GitHub

1. Open `https://github.com/<USER>/<REPO>`.
2. **Code â†’ Download ZIP**.
3. Unzip, then:

Windows PowerShell:

```powershell
cd <REPO>-main
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install .
```

macOS / Linux:

```bash
cd <REPO>-main
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

### Option C â€” install from a GitHub Release

Download `3d_dots-<VERSION>-py3-none-any.whl` from the release, then:

```bash
pip install 3d_dots-<VERSION>-py3-none-any.whl
```

---

## 8. Publish to PyPI (optional but best for `pip install 3d-dots`)

The package name `3d-dots` was not found on PyPI when this guide was written, but
availability can change. Check again before publishing:

```bash
pip index versions 3d-dots
```

### 8.1 TestPyPI first

```bash
python -m twine upload --repository testpypi dist/*
```

Install from TestPyPI:

```bash
pip install --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ 3d-dots
```

### 8.2 Real PyPI

Create a PyPI account and API token, then:

```bash
python -m twine upload dist/*
```

Or use `~/.pypirc` / environment variables:

```bash
export TWINE_USERNAME=__token__
export TWINE_PASSWORD=pypi-<your-token>
python -m twine upload dist/*
```

Once published, anyone can install with:

```bash
pip install 3d-dots
uv add 3d-dots
```

### 8.3 Trusted publishing / GitHub Actions

For repeatable releases, configure PyPI **Trusted Publishing** for the GitHub
repository and add a release workflow. A minimal workflow after that setup:

```yaml
name: publish
on:
  release:
    types: [published]
jobs:
  publish:
    runs-on: ubuntu-latest
    permissions:
      id-token: write
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install build
      - run: python -m build
      - uses: pypa/gh-action-pypi-publish@release/v1
```

Put that in `.github/workflows/publish.yml`, configure the PyPI trusted publisher
for the repo, then publish a GitHub Release.

---

## 9. User-facing install commands to put in README

```bash
# from PyPI, after publishing
pip install 3d-dots

# from GitHub
pip install "git+https://github.com/<USER>/<REPO>.git"

# from a downloaded wheel
pip install 3d_dots-<VERSION>-py3-none-any.whl

# uv
uv add 3d-dots
uv add "git+https://github.com/<USER>/<REPO>.git"
```

Then:

```bash
3ddots-demo
# or
python -c "import threeddots; print(threeddots.__version__ if hasattr(threeddots, '__version__') else '3D DOTS')"
```

---

## 10. Final verification checklist

```bash
pytest -q
ruff check src tests examples
python -m build
python -m twine check dist/*
python examples/spacecraft_test.py --no-live
```

On GitHub:

- [ ] README renders.
- [ ] LICENSE is visible.
- [ ] release contains `.whl` and `.tar.gz`.
- [ ] `pip install "git+https://github.com/<USER>/<REPO>.git"` works in a clean venv.
- [ ] `3ddots --help` works after installation.
- [ ] A generated HTML page opens and renders in the browser.
- [ ] If published: `pip install 3d-dots` works from PyPI.
