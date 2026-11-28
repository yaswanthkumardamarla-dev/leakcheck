# Running leakcheck on a Kaggle GPU

The attack is slow on CPU, so full runs use a free Kaggle GPU. The notebook clones this repo, so
there is nothing to upload.

## Once

Verify your phone number in your Kaggle account settings: GPUs and notebook internet access both
need it.

## Each run

1. **Code** → **New Notebook**. Right-hand panel → **Session options**: Accelerator **GPU T4 x2**,
   Internet **On**.
2. Add two cells: the setup, then the run you want (below).
3. **Save Version** → **Save & Run All (Commit)**. This runs on Kaggle's side and keeps the output,
   so you can close the browser. (Running cells interactively instead loses everything if the
   session restarts.)
4. When it's done, open the notebook's page → **Output** → download `results`, and put the files
   in this repo's `results/` folder: `<name>.json` at the top, `guesses.jsonl` under
   `results/raw/<name>/`. Then `leakcheck report results/<name>.json`.

**Setup cell** (about 2 minutes; pip's "dependency conflicts" list is about Kaggle's other packages
and is fine)
```python
!git clone -q https://github.com/yaswanthkumardamarla-dev/leakcheck /tmp/code
%cd /tmp/code
!git log --oneline -1
!pip install -q -r requirements.txt
```

**Run cells used for the published results**

Defenses and their search cost (`defenses-1000`, about 75 minutes):
```python
!python -m leakcheck.run --records 1000 --steps 20 --defenses none,noise:0.5,noise:1,binary,int8,noise:2,noise:0.25,int4,noise:0.1 --utility --name defenses-1000 --out /kaggle/working/results
```

A stronger attacker: beam search over 4 candidate sentences per step (`beam4-1000`, about 2 hours):
```python
!PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m leakcheck.run --records 1000 --steps 20 --beam 4 --batch 16 --defenses none,noise:0.5,noise:1,binary --name beam4-1000 --out /kaggle/working/results
```

Results are written after each defense, so a run cut short keeps what finished. If a run fails,
the version's **Logs** show why.
