---
title: leakcheck
emoji: 🔓
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Watch an embedding turn back into text, step by step
---

# leakcheck replay demo

A replay of a real embedding inversion attack: pick a synthetic sentence and a defense, and watch the
attacker's guess sharpen over 20 correction steps, with the sensitive values it recovers marked.

Every step was computed by leakcheck and recorded by `demo/build.py`; the page itself needs no
server. Code, method and full results:
[github.com/yaswanthkumardamarla-dev/leakcheck](https://github.com/yaswanthkumardamarla-dev/leakcheck).
To attack sentences of your own, run the live demo locally: `python space/app.py`.
