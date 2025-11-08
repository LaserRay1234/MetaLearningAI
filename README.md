# Reptile meta-learning demo

This small project demonstrates a minimal implementation of the Reptile meta-learning algorithm
using PyTorch. It uses synthetic sine-wave regression tasks (a common toy problem used in MAML/Reptile tutorials).

Files added:

- `Python/CoL-Meta/meta.py` — runnable demo script. Run `python meta.py` from that folder.
- `Python/CoL-Meta/reptile.py` — Reptile trainer (inner adaptation + outer update).
- `Python/CoL-Meta/model.py` — small MLP used for regression.
- `Python/CoL-Meta/utils.py` — task generator for sine-wave tasks.
- `Python/requirements.txt` — suggested dependencies.

Quick start
------------

1. Create a virtual environment and install dependencies. On Windows PowerShell:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r "Python/requirements.txt"
```

2. Run the demo (from the repository root):

```powershell
python "Python/CoL-Meta/meta.py" --meta-iters 50
```

Notes
-----
- If you don't have a GPU-enabled PyTorch, run with `--device cpu` (default).
- This is a minimal educational implementation. For production or large experiments consider
  batching tasks, using higher-performance optimizers, checkpointing, and better logging.

Next steps / improvements
-------------------------
- Add support for multiple tasks per meta-update (meta-batch).
- Add command-line options for number of tasks per meta-step, checkpointing, and learning-rate schedules.
- Add a small unit test that checks the model's forward pass and a short meta-run.
