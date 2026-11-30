# fisheye (vendored)

A copy of the `fisheye` sonar detection, tracking and counting package, included so the box
pipelines in this repository run without access to its development repository.

- Upstream: https://github.com/fisheye-sonar/fisheye (MIT License, see `LICENSE`)
- Snapshot: development commit `f10cfccf6265c41b1ba332cb8a3ffc6b2a2e7cc0` (version 1.0.0-beta.5),
  plus one 5-line change to `fisheye/utils.py` that the paper's runs carried.
- Only the importable package and its `pyproject.toml` are included; upstream tests, example scripts
  and model cards are not.

Install with `setup/install_fisheye.sh`.
