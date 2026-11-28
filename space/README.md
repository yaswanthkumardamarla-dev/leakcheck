---
title: leakcheck
emoji: 🔓
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.15.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Watch a sentence get rebuilt from its embedding alone
---

# leakcheck demo

Type a sentence and watch an embedding inversion attack rebuild it from the vector alone, with or
without a defense. Code, method and full results:
[github.com/yaswanthkumardamarla-dev/leakcheck](https://github.com/yaswanthkumardamarla-dev/leakcheck).

Run it locally: `pip install gradio==6.15.0`, then `python space/app.py`. This folder is also ready to
deploy as a Gradio Space (`requirements.txt` installs leakcheck from GitHub), which on Hugging Face
needs a PRO plan; the free hosted demo is the replay in `demo/`.
