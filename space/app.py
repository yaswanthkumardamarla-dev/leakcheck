"""leakcheck demo: type a sentence, embed it, and watch an inversion attack rebuild it from the vector.

Runs on CPU. Models (~2 GB) download on first start.
"""
from __future__ import annotations

import html
import re

import gradio as gr

from leakcheck import defenses
from leakcheck.attack import GTREmbedder, Inverter
from leakcheck.pii import MAX_TOKENS
from leakcheck.score import normalize, token_f1

EMBEDDER, INVERTER = GTREmbedder(), Inverter()

DEFENSES = {
    "None": "none",
    "Noise 0.5 (keeps 99% of search quality)": "noise:0.5",
    "Noise 1 (keeps 93% of search quality)": "noise:1",
}
EXAMPLES = [
    "Patient Maria Lopez was seen on March 3, 2024 and billed $1,250 for the MRI.",
    "Called Dana Reyes at 415-555-0199 about the overdue balance of $480.",
    "Offer letter for Priya Raman: salary $130,000, start date June 17, 2025.",
    "Refund of $135 issued to Rebecca Wagner on June 18, 2023.",
]

CSS = """
.lc-out{font-size:15px;line-height:1.6}
.lc-step{color:var(--body-text-color-subdued);font-size:13px;margin:0 0 6px}
.lc-guess{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:15px;padding:12px 14px;
  border:1px solid var(--border-color-primary);border-radius:8px;background:var(--background-fill-secondary)}
.lc-guess mark{background:color-mix(in srgb,#dc3c3d 16%,transparent);color:inherit;border-bottom:2px solid #dc3c3d;padding:0 1px}
.lc-meta{margin-top:10px;font-size:14px}
.lc-history{margin-top:14px;font-size:13px;color:var(--body-text-color-subdued)}
.lc-history div{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
"""


def marked(guess: str, original: str) -> str:
    """The guess, with every word that also appears in the original marked."""
    known = set(re.findall(r"\w+", normalize(original)))
    out, pos = [], 0
    for m in re.finditer(r"\w+", guess):
        out.append(html.escape(guess[pos:m.start()]))
        word = html.escape(m.group())
        out.append(f"<mark>{word}</mark>" if normalize(m.group()) in known else word)
        pos = m.end()
    out.append(html.escape(guess[pos:]))
    return "".join(out)


def render(original: str, step: int, steps: int, guess: str, history: list[str], done: bool) -> str:
    status = "Done" if done else f"Correcting… step {step} of {steps}"
    lines = "".join(f"<div>step {i}: {html.escape(g)}</div>" for i, g in enumerate(history[:-1]))
    overlap = f'<div class="lc-meta"><b>{token_f1(original, guess):.0%}</b> of the words came back.</div>' if done else ""
    return (f'<div class="lc-out"><p class="lc-step">{status} · highlighted words match your sentence</p>'
            f'<div class="lc-guess">{marked(guess, original)}</div>{overlap}'
            + (f'<div class="lc-history">{lines}</div>' if lines else "") + "</div>")


def attack(text: str, defense_label: str, steps: int):
    text = " ".join((text or "").split())
    if not text:
        raise gr.Error("Type a sentence first.")
    n_tokens = len(EMBEDDER.tokenizer(text).input_ids)
    if n_tokens > MAX_TOKENS:
        gr.Warning(f"That sentence is {n_tokens} tokens; the attack model was trained on up to {MAX_TOKENS}, "
                   "so only the start can come back.")
    stored = defenses.apply(DEFENSES[defense_label], EMBEDDER.embed([text]))
    history: list[str] = []
    for step, (guess,) in INVERTER.invert_steps(stored, steps=int(steps)):
        guess = " ".join(guess.split())
        history.append(guess)
        yield render(text, step, int(steps), guess, history, done=step == int(steps))


with gr.Blocks(title="leakcheck: what your embeddings give away") as demo:
    gr.Markdown(
        "# What your embeddings give away\n"
        "Type a sentence. It is turned into an embedding (768 numbers, as a vector database would store it), "
        "and an inversion attack ([vec2text](https://arxiv.org/abs/2310.06816)) rebuilds the text **from the "
        "numbers alone**, refining its guess one step at a time. Try a defense to see what it leaves behind.\n\n"
        "Nothing you type is stored. Use made-up details. "
        "[Code and full results](https://github.com/yaswanthkumardamarla-dev/leakcheck)")
    with gr.Row():
        with gr.Column(scale=3):
            text = gr.Textbox(label="Sentence (up to about 25 words)", lines=2, max_length=300,
                              value=EXAMPLES[0])
            with gr.Row():
                defense = gr.Radio(list(DEFENSES), value="None", label="Defense applied before storing")
                steps = gr.Slider(0, 20, value=12, step=1, label="Correction steps",
                                  info="Each takes a few seconds on this free CPU")
            go = gr.Button("Attack the embedding", variant="primary")
        with gr.Column(scale=4):
            out = gr.HTML(label="What the attacker recovers",
                          value='<p class="lc-step">The attacker\'s guess appears here, one correction step at a time.</p>')
    gr.Examples(EXAMPLES, inputs=text)
    go.click(attack, inputs=[text, defense, steps], outputs=out, concurrency_limit=1)
    text.submit(attack, inputs=[text, defense, steps], outputs=out, concurrency_limit=1, api_visibility="private")

if __name__ == "__main__":
    demo.queue(max_size=20).launch(css=CSS)
