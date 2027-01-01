# Optional multi-camera fusion

The research adapter runs the [data_fusion](https://github.com/Secret-Lin/data_fusion)
`FusionManager` and GTSAM iSAM2 inside the HoloSync process. Git records the
backend revision separately at `external/data_fusion`. The collaboration server
and the built-in `holosync` estimator work without this dependency.

## Set up the research backend

From a Git checkout of HoloSync, initialize the pinned submodule.

```sh
git submodule update --init external/data_fusion
git submodule status external/data_fusion
```

Use the HoloSync Python environment with NumPy, SciPy and compatible GTSAM 4.2
bindings. The adapter uses the CPU solver. It does not require the backend's
dataset, tracking models, GPU inference stack or standalone server.
For an isolated setup using conda-forge, run these commands from the project
root. Choose a new environment name if this one already exists.

```sh
conda create -n holosync-fusion -c conda-forge python=3.12 pip numpy scipy gtsam=4.2
conda activate holosync-fusion
python -m pip install -e .
python -m tools.check_research_fusion
```

The check passes three synthetic positions through the actual solver. Two
support a position of 0.101 m along X and the third is an outlier. A successful
run prints `Research fusion OK`. This exercises software integration only.
It does not assess camera calibration, physical accuracy or real-time latency.

## Select a checkout

An explicit `research_platform_path` in a trusted local configuration takes
precedence over `HOLOSYNC_RESEARCH_PLATFORM_PATH`. Without either option, the
adapter uses the pinned submodule in the source tree. Relative overrides resolve
from the current working directory. Set an absolute path for non-editable
installs or when using a source archive without Git submodules.

```sh
python -m tools.check_research_fusion --research-platform-path ../data_fusion
```

Use a single trusted checkout per process. Restart Python after switching
checkouts because the backend imports top-level Python modules. Older revisions
without `core/pose_consensus.py`, observation capture times or sensor attribution
are incompatible. Reinitialize the pinned submodule and check the selected
Python environment if startup fails.

The `research` mode fails on a missing dependency. Where a workflow supports
both estimators, select `--backend holosync` explicitly to use the built-in
estimator. Research-only workflows still require the external backend.
