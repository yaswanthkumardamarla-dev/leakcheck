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

**Cell 1: set up** (about 2 minutes)
```python
import glob, os, shutil
attack = glob.glob("/kaggle/input/**/leakcheck/attack.py", recursive=True)[0]
shutil.copytree(os.path.dirname(os.path.dirname(attack)), "/kaggle/working/code", dirs_exist_ok=True)
os.chdir("/kaggle/working/code")
!pip install -q -r requirements.txt
!python -c "import torch, transformers, vec2text; print('READY | transformers', transformers.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```
The last line must print `READY | transformers 4.46.3 | GPU: Tesla T4`. If it prints an error
instead, the install failed: copy the first `ERROR` line pip printed above it. The "dependency
conflicts" list pip prints is about Kaggle's other packages and is fine.

**Cell 2: quick check** (about 3 minutes, mostly downloading models and the SciFact benchmark)
```python
!python -m scripts.run_eval --records 20 --steps 20 --defenses none,noise:1 --utility --utility-docs 500 --name check --out /kaggle/working/results
```

**Cell 3: full run**, every defense plus search quality (about an hour; progress prints as it goes)
```python
!python -m scripts.run_eval --records 1000 --steps 20 --defenses none,noise:0.5,noise:1,binary,int8,noise:2,noise:0.25,int4,noise:0.1 --utility --name defenses-1000 --out /kaggle/working/results
!cd /kaggle/working && zip -qr results.zip results && ls -la results.zip
```

5. When it finishes, open the **Output** panel (or the folder icon → `/kaggle/working`) and
   download `results.zip`. Unzip it into the repo's `results/` folder.
