# Installation

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt && pip install -e ".[dev]"
    pytest -q

Optional: `pip install -e ".[capture]"` (OpenCV, MediaPipe) and `".[gnn]"` (PyTorch, PyG), needed from phases 3 and 5.
Keys: copy `.env.example` to `.env` and generate keys as described in it. Never commit `.env`.
