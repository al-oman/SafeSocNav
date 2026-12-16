# SafeSocNav
Evaluation of different safety mechanisms for learned/generative social navigation.

## Install

Tested on macOS (Apple Silicon), Python 3.10, CPU only.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Build Python-RVO2 (ORCA) from the copy in this repo:

```bash
rm -rf Python-RVO2/build Python-RVO2/dist Python-RVO2/pyrvo2.egg-info
export CMAKE_POLICY_VERSION_MINIMUM=3.5
pip install --no-build-isolation ./Python-RVO2
python -c "import rvo2; print('ok')"
```

Notes:
- `--no-build-isolation`: RVO2's `setup.py` imports Cython but doesn't declare it, so pip's isolated build env can't find it.
- `CMAKE_POLICY_VERSION_MINIMUM=3.5`: RVO2's `CMakeLists.txt` asks for CMake 2.8, which CMake 4.x refuses without this.
- `numpy<2`: gym 0.26 breaks on numpy 2.
