# Troubleshooting

**The first generation takes much longer than the rest.**
The simulation kernels are compiled on first use, which takes 10 to 30 seconds. They are
cached, so the next run starts straight away. If it happens every time, the cache folder
(`__pycache__` next to the installed package) may not be writable.

**`KeyError: Unknown sensor 'X'`**
The class name is misspelt, or it comes from a plugin that is not listed in `--plugins`.
The error message lists every known name.

**`Cannot find sensor with id N`**
An explicit network input or output refers to an `id` that no sensor or actuator has.
Check the `id=` values, or use `inputs=auto, outputs=auto`.

**`Found X weights, but need Y`**
The genome does not fit the network. This happens when you change sensors, actuators or
`hidden_nodes` and then replay an old population, or when the weights in `weights=(...)`
were evolved for another setup. `pybotevolver info` shows the expected genome length.

**Fitness stays at 0.**
* Check the task with a random controller: `pybotevolver view experiment.conf`.
* Make the task easier at first: fewer prey farther apart, a bigger nest, more steps, or
  `SimpleForagingEvaluationFunction`, which rewards partial progress.
* Make sure the robots can sense what matters: the range of each sensor, and
  `elevations` in 3D.

**The viewer window does not open.**
Over SSH or on a headless machine there is no display. Save to a file instead with
`--save run.gif`. On macOS, use a Python that was installed with Tk support.

**Saving an `.mp4` fails.**
Install `ffmpeg` and make sure it is on your PATH, or save a `.gif`.

**Evolution uses too much memory or slows the computer down.**
Use fewer workers (`--workers 4`) or a smaller `max_batch` in `--executor`.

**Windows: workers crash, or the script runs twice.**
Wrap the script's code in `if __name__ == "__main__":`. See [Python API](python-api.md#windows-and-the-spawn-start-method).

**I want the pure NumPy version without Numba.**
Set `PYBOTEVOLVER_NO_NUMBA=1`. Results are the same but much slower. It is meant
for debugging.
