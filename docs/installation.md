# Installation

## Requirements

* Python 3.9 or newer (3.10 to 3.12 on [Intel Macs](#intel-macs))
* NumPy and Numba (installed automatically)
* Optional: Matplotlib for the viewer, Pillow to save GIFs, PyYAML for `.yaml` experiments,
  and `ffmpeg` on your PATH to save `.mp4` replays.

PyBotEvolver runs on macOS, Linux and Windows. Evaluation uses every CPU core by default.

## Install from the repository

```bash
git clone https://github.com/somoa/PyBotEvolver.git
cd PyBotEvolver
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[viewer,yaml,dev]"
```

The extras are:

| Extra | Installs | Needed for |
|---|---|---|
| `viewer` | matplotlib, pillow | `pybotevolver view` |
| `yaml` | pyyaml | `.yaml` experiment files |
| `web` | torch | deep RL in the [web app](web.md) (`pybotevolver web` works without it, with evolution only) |
| `dev` | pytest | running the tests |

### Intel Macs

Use Python 3.10 to 3.12. The newest Numba and PyTorch no longer have ready-made builds for
Intel Macs, so the install picks the last versions that do (Numba 0.62, PyTorch 2.2, and NumPy 1
with PyTorch). With Python 3.13 the `web` extra leaves PyTorch out, so the web app offers
evolution only, and the `rl` extra cannot be installed. Python 3.14 is not supported.

If an install stops at `Failed to build llvmlite`, update PyBotEvolver and install again in a
new environment:

```bash
uv venv --clear --python 3.12
uv pip install -e ".[web]"
```

## Check the installation

```bash
pybotevolver info examples/forage.conf
python -m pytest -q
```

`info` prints the robots, sensors, actuators and genome size of an experiment. The tests
take about ten seconds.

The first run of any experiment compiles the simulation kernels, which takes 10 to 30
seconds. The compiled code is cached, so later runs start straight away.

## Building this manual as a website

The manual is plain Markdown in `docs/` and reads fine on GitHub. To build a searchable
website from it:

```bash
pip install mkdocs
mkdocs serve        # preview on http://127.0.0.1:8000
mkdocs build        # static site in site/
```
