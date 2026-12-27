import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

# weights and settings exported by train.py
m = json.loads((Path(__file__).parent / "model.json").read_text())
w = {k: np.array(v) for k, v in m["weights"].items()}
app = FastAPI()

# one patch of the quilt per input:
# column name, label, input type, start value, unit, (min, max, step), css classes
PATCHES = [
    ("Sleep Duration", "Sleep per night", "range", 6.5, "hours", (4, 10, 0.1), "w4 mustard"),
    ("Sleep Disorder", "Sleep disorder", "select", "None", "", None, "w2 indigo full"),
    ("Stress Level", "Stress level", "range", 7, "out of 10", (1, 10, 1), "w3 red"),
    ("Physical Activity Level", "Activity per day", "range", 40, "minutes", (0, 120, 5), "w3 stripe"),
    ("Daily Steps", "Steps per day", "number", 6000, "", (0, 20000, 1), "w2 teal"),
    ("Heart Rate", "Resting heart rate", "number", 72, "bpm", (50, 110, 1), "w2 mustard"),
    ("Blood Pressure", "Blood pressure", "text", "125/80", "", None, "w2 indigo"),
    ("Age", "Age", "number", 30, "years", (18, 80, 1), "w2 stripe"),
    ("Gender", "Gender", "select", "Male", "", None, "w2 red"),
    ("BMI Category", "BMI category", "select", "Normal", "", None, "w2 teal"),
    ("Occupation", "Job", "select", "Doctor", "", None, "w3 mustard"),
]


@app.post("/predict")
def predict(person: dict):
    person = dict(person)
    top, bottom = person.pop("Blood Pressure").split("/")
    person["Systolic"], person["Diastolic"] = top, bottom
    # numeric columns come first (scale), the rest are one-hot
    n = len(m["mean"])
    x = np.zeros(len(m["columns"]))
    for i, column in enumerate(m["columns"]):
        if i < n:
            x[i] = (float(person[column]) - m["mean"][i]) / m["std"][i]
        else:
            name, value = column.split("_", 1)
            x[i] = 1.0 if person[name] == value else 0.0
    # forward pass by hand, same layers as Net
    x = np.maximum(0, w["fc1.weight"] @ x + w["fc1.bias"])
    x = np.maximum(0, w["fc2.weight"] @ x + w["fc2.bias"])
    y = w["out.weight"] @ x + w["out.bias"]
    return {"sleep_quality": round(float(y[0]), 2)}


# html for one input
def make_patch(name, label, kind, value, unit, limits, css):
    key = name.replace(" ", "-")
    field = f'id="{key}" name="{name}"'
    if limits:
        field += ' min="{}" max="{}" step="{}"'.format(*limits)

    if kind == "select":
        options = [c.split("_", 1)[1] for c in m["columns"] if c.startswith(name + "_")]
        # "None" has no column of its own (all zeros), so add it by hand
        if name == "Sleep Disorder":
            options.insert(0, "None")
        items = "".join(f"<option{' selected' if o == value else ''}>{o}</option>" for o in options)
        control = f"<select {field}>{items}</select>"
    elif kind == "range":
        control = (f'<div class="value"><output for="{key}">{value}</output> <span>{unit}</span></div>'
                   f'<input type="range" {field} value="{value}">')
    else:
        if kind == "text":
            field += r' pattern="\d{2,3}/\d{2,3}" title="Two numbers, like 125/80"'
        control = f'<div class="value"><input type="{kind}" {field} value="{value}" required> <span>{unit}</span></div>'
    return f'<div class="patch {css}"><label for="{key}">{label}</label>{control}</div>'


# 10 cross-stitches = 20 threads, each thread is worth half a point
THREADS = "".join(f'<path d="M{x + 4} 16L{x + 16} 4"/><path d="M{x + 4} 4L{x + 16} 16"/>'
                  for x in range(0, 200, 20))


@app.get("/", response_class=HTMLResponse)
def home():
    patches = "".join(make_patch(*p) for p in PATCHES)
    return PAGE.replace("[PATCHES]", patches).replace("[THREADS]", THREADS)


# the page is a bed from above: pillow = result, quilt = form
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sleep Quality Predictor</title>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Caprasimo&family=Hanken+Grotesk:wght@400..700&display=swap">
<style>
:root {
  --ink: #1c2452;
  --sheet: #bcd0e8;
  --sheet-dark: #b1c7e2;
  --linen: #fbfcff;
  --mustard: #efbd45;
  --red: #b5342f;
  --teal: #1f6d63;
  --indigo: #34458f;
  --display: "Caprasimo", "Cooper Black", Georgia, serif;
}
* { box-sizing: border-box; margin: 0; }
body {
  min-height: 100vh;
  color: var(--ink);
  font: 1rem/1.45 "Hanken Grotesk", "Segoe UI", sans-serif;
  /* striped cotton sheet */
  background: repeating-linear-gradient(90deg, var(--sheet) 0 22px, var(--sheet-dark) 22px 44px);
}
.bed { display: grid; grid-template-columns: minmax(320px, 5fr) 8fr; min-height: 100vh; }

/* left side: title and pillow */
.top {
  position: sticky; top: 0; height: 100vh; min-height: 560px;
  display: flex; flex-direction: column; justify-content: space-between;
  padding: clamp(1.5rem, 3vw, 3rem);
}
h1 { font: 400 clamp(2.4rem, 4.2vw, 4rem)/1 var(--display); letter-spacing: -.01em; }
.pillow {
  position: relative; display: grid; place-content: center; justify-items: center;
  min-height: 340px; padding: 2.5rem; text-align: center;
}
.pillow > svg { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; filter: drop-shadow(0 14px 14px #1c245238); }
.pillow > div { position: relative; max-width: 17rem; }
#score { font: 400 clamp(5rem, 9vw, 8rem)/.95 var(--display); }
#score:empty { display: none; }
#message { text-wrap: balance; }
.stitches { display: block; width: 100%; margin: .9rem 0; fill: none; stroke-width: 3; stroke-linecap: round; }
.guide { stroke: #d5dff0; }
.thread { stroke: var(--red); }
.thread path { stroke-dasharray: 17; stroke-dashoffset: 17; opacity: 0; }
.thread .sewn { stroke-dashoffset: 0; opacity: 1; }
.note { font-size: .95rem; max-width: 24rem; }

/* right side: quilt with a folded sheet on its edge */
.quilt {
  position: relative; display: grid; grid-template-columns: repeat(6, 1fr); grid-auto-rows: minmax(128px, 1fr);
  border-left: 44px solid var(--linen);
  box-shadow: -10px 0 24px #1c245233;
}
/* hem line on the folded sheet */
.quilt::before { content: ""; position: absolute; top: 0; bottom: 0; left: -16px; border-left: 2px solid #c9d6ea; }
.patch {
  --thread: #1c245280;
  position: relative; display: flex; flex-direction: column; justify-content: space-between; gap: .5rem;
  padding: 1.5rem 1.6rem;
}
/* running stitch around every patch, turns solid on the one in use */
.patch::before {
  content: ""; position: absolute; inset: 9px; pointer-events: none;
  border: 2px dashed var(--thread);
}
.patch:focus-within::before { border: 3px solid currentColor; }
.w2 { grid-column: span 2; }
.w3 { grid-column: span 3; }
.w4 { grid-column: span 4; }
.mustard { background: var(--mustard); }
.stripe { background: repeating-linear-gradient(90deg, #eef3fb 0 10px, #dfe8f5 10px 12px); }
.red, .teal, .indigo { color: #fff; --thread: #ffffff8c; }
.red { background: var(--red); }
.teal { background: var(--teal); }
.indigo { background: var(--indigo); }

label { font-weight: 500; }
.value { display: flex; align-items: baseline; gap: .4rem; }
output, .value input, select { font: 600 1.7rem/1.2 "Hanken Grotesk", "Segoe UI", sans-serif; color: inherit; }
.value input, select { width: 100%; min-width: 0; padding: 0; border: 0; border-radius: 0; background: none; outline: 0; }
.value input[type=number] { width: 5.5ch; appearance: textfield; -moz-appearance: textfield; }
@supports (field-sizing: content) { .value input[type=number] { width: auto; min-width: 2ch; field-sizing: content; } }
input::-webkit-inner-spin-button { appearance: none; }
select {
  appearance: none; cursor: pointer; padding-right: 1.6rem; text-overflow: ellipsis;
  background: linear-gradient(45deg, #0000 48%, currentColor 52%) right 9px center / 9px 9px no-repeat,
              linear-gradient(-45deg, #0000 48%, currentColor 52%) right 0 center / 9px 9px no-repeat;
}
option { color: var(--ink); background: #fff; font-size: 1rem; }

/* slider: a thread with a sewing button on it */
input[type=range] { appearance: none; width: 100%; height: 30px; background: none; color: inherit; cursor: pointer; outline: 0; }
input[type=range]::-webkit-slider-runnable-track { height: 3px; background: currentColor; border-radius: 2px; }
input[type=range]::-moz-range-track { height: 3px; background: currentColor; border-radius: 2px; }
input[type=range]::-webkit-slider-thumb {
  appearance: none; width: 30px; height: 30px; margin-top: -13.5px; border: 0; border-radius: 50%;
  background: radial-gradient(circle at 38% 38%, var(--ink) 2px, #0000 2.6px), radial-gradient(circle at 62% 38%, var(--ink) 2px, #0000 2.6px),
              radial-gradient(circle at 38% 62%, var(--ink) 2px, #0000 2.6px), radial-gradient(circle at 62% 62%, var(--ink) 2px, #0000 2.6px), var(--linen);
  box-shadow: inset 0 0 0 3px #c9d6ea, 0 2px 4px #1c245266;
}
input[type=range]::-moz-range-thumb {
  width: 30px; height: 30px; border: 0; border-radius: 50%;
  background: radial-gradient(circle at 38% 38%, var(--ink) 2px, #0000 2.6px), radial-gradient(circle at 62% 38%, var(--ink) 2px, #0000 2.6px),
              radial-gradient(circle at 38% 62%, var(--ink) 2px, #0000 2.6px), radial-gradient(circle at 62% 62%, var(--ink) 2px, #0000 2.6px), var(--linen);
  box-shadow: inset 0 0 0 3px #c9d6ea, 0 2px 4px #1c245266;
}

/* the last patch is the button */
button.patch {
  --thread: #ffffff8c;
  justify-content: center; align-items: center; border: 0; cursor: pointer; outline: 0;
  color: #fff; background: var(--ink); font: 400 1.7rem/1.1 var(--display);
}
button.patch:hover { --thread: var(--mustard); color: var(--mustard); }
button.patch:active { background: #11183d; }

/* phone: pillow on top, quilt below */
@media (max-width: 860px) {
  .bed { display: block; }
  .top { position: static; height: auto; min-height: 0; gap: 1.5rem; padding: 1.5rem 1.25rem 2rem; }
  .pillow { min-height: 270px; }
  .quilt { grid-template-columns: 1fr 1fr; grid-auto-rows: minmax(112px, auto); border-left: 0; border-top: 32px solid var(--linen); box-shadow: 0 -8px 20px #1c245233; }
  .quilt::before { top: -13px; bottom: auto; left: 0; right: 0; border-left: 0; border-top: 2px solid #c9d6ea; }
  .w2 { grid-column: span 1; }
  .w3, .w4, .full { grid-column: span 2; }
}
@media (prefers-reduced-motion: no-preference) {
  html { scroll-behavior: smooth; }
  .thread .sewn { transition: stroke-dashoffset .18s linear calc(var(--i) * 70ms), opacity 0s calc(var(--i) * 70ms); }
}
</style>
</head>
<body>
<main class="bed">
  <section class="top">
    <h1>Sleep quality predictor</h1>
    <div class="pillow" id="pillow">
      <svg viewBox="0 0 400 300" preserveAspectRatio="none" aria-hidden="true">
        <path d="M8 10Q200 34 392 10Q374 150 392 290Q200 266 8 290Q26 150 8 10Z" fill="#fbfcff" stroke="#fbfcff" stroke-width="12" stroke-linejoin="round"/>
        <path d="M22 24Q200 46 378 24Q362 150 378 276Q200 254 22 276Q38 150 22 24Z" fill="none" stroke="#c9d6ea" stroke-width="2" vector-effect="non-scaling-stroke"/>
      </svg>
      <div aria-live="polite">
        <p id="score"></p>
        <svg class="stitches" viewBox="0 0 200 20" aria-hidden="true"><g class="guide">[THREADS]</g><g class="thread">[THREADS]</g></svg>
        <p id="message">Fill in the quilt, then press Predict. Your score out of 10 gets stitched here.</p>
      </div>
    </div>
    <p class="note">A PyTorch model trained on the Sleep Health and Lifestyle dataset makes this estimate. It is a student project, not medical advice.</p>
  </section>

  <form class="quilt" id="quilt">
    [PATCHES]
    <button class="patch w3">Predict</button>
  </form>
</main>
<script>
const AVERAGE = 7.2;  // mean sleep quality in sleep_data.csv
const threads = document.querySelectorAll(".thread path");
threads.forEach((t, i) => t.style.setProperty("--i", i));

// show the slider value while it moves
quilt.oninput = (e) => {
  if (e.target.type === "range") e.target.parentNode.querySelector("output").value = e.target.value;
};

function show(text, value) {
  score.textContent = value ?? "";
  message.textContent = text;
  threads.forEach((t, i) => t.classList.toggle("sewn", i < Math.round((value ?? 0) * 2)));
  pillow.scrollIntoView({block: "nearest"});
}

quilt.onsubmit = async (e) => {
  e.preventDefault();
  try {
    const r = await fetch("/predict", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(Object.fromEntries(new FormData(quilt)))});
    if (!r.ok) return show("That didn't work. Check the numbers on the quilt and press Predict again.");
    // unusual inputs can push the model past the 1 to 10 scale
    const value = Math.min(10, Math.max(1, (await r.json()).sleep_quality)).toFixed(1);
    const word = value > AVERAGE + 0.3 ? "Better than average." : value < AVERAGE - 0.3 ? "Below average." : "About average.";
    show(`${word} People in the dataset rate their sleep ${AVERAGE} out of 10.`, value);
  } catch {
    show("No answer from the server. Check your connection and press Predict again.");
  }
};
</script>
</body>
</html>"""

