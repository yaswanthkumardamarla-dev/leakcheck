# Running leakcheck on a Kaggle GPU

The attack is slow on CPU, so full runs use a free Kaggle GPU.

## One-time setup

1. Verify your phone number in your Kaggle account settings. GPUs and notebook internet access
   both need it.
2. Build the code bundle from the repo root:
   `git archive --format=zip -o dist/leakcheck-code.zip HEAD leakcheck scripts requirements.txt`
3. Kaggle → **Datasets** → **New Dataset** → upload `dist/leakcheck-code.zip`, title it
   `leakcheck-code`, keep it private. When the code changes, rebuild the zip and choose
   **New Version** on the same dataset.

## Each run

1. **Code** → **New Notebook**.
2. Right-hand panel → **Session options**: Accelerator **GPU T4 x2** (or P100), Internet **On**.
3. **Add Input** → **Your Datasets** → `leakcheck-code`.
4. Paste and run these cells in order.

**Cell 1: set up** (about 2 minutes; pip prints dependency-conflict warnings, which are fine)
```python
import glob, os, shutil
attack = glob.glob("/kaggle/input/**/leakcheck/attack.py", recursive=True)[0]
shutil.copytree(os.path.dirname(os.path.dirname(attack)), "/kaggle/working/code", dirs_exist_ok=True)
os.chdir("/kaggle/working/code")
!pip install -q -r requirements.txt
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import sys, transformers, vec2text; print('READY: python', sys.version.split()[0], '| transformers', transformers.__version__)"
```
The last line must print `READY: ...`. If it prints an error instead, the install failed: copy the
first `ERROR` line pip printed above it.

**Cell 2: quick check** (about 2 minutes, mostly downloading models)
```python
!python -m scripts.run_eval --records 20 --steps 0,20 --name check --out /kaggle/working/results
```

**Cell 3: full run** (progress prints as it goes)
```python
!python -m scripts.run_eval --records 500 --steps 0,20,50 --name gpu-500 --out /kaggle/working/results
!cd /kaggle/working && zip -qr results.zip results && ls -la results results.zip
```

5. When it finishes, open the **Output** panel (or the folder icon → `/kaggle/working`) and
   download `results.zip`. Unzip it into the repo's `results/` folder.
