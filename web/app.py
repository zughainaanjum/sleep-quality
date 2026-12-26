import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

# weights and settings exported by train.py
m = json.loads((Path(__file__).parent / "model.json").read_text())
w = {k: np.array(v) for k, v in m["weights"].items()}
app = FastAPI()

EXAMPLE = {"Gender": "Male", "Age": 30, "Occupation": "Doctor", "Sleep Duration": 6.5,
           "Physical Activity Level": 40, "Stress Level": 7, "BMI Category": "Normal",
           "Blood Pressure": "125/80", "Heart Rate": 72, "Daily Steps": 6000,
           "Sleep Disorder": "None"}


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


# simple form page, dropdowns built from the columns
@app.get("/", response_class=HTMLResponse)
def home():
    fields = ""
    for name, value in EXAMPLE.items():
        options = [c.split("_", 1)[1] for c in m["columns"] if c.startswith(name + "_")]
        if options:
            items = "".join(f"<option{' selected' if o == value else ''}>{o}</option>" for o in options)
            fields += f'<p>{name}<br><select name="{name}">{items}</select></p>'
        else:
            fields += f'<p>{name}<br><input name="{name}" value="{value}" required></p>'
    return f"""<meta name="viewport" content="width=device-width, initial-scale=1">
<body style="font-family:sans-serif;max-width:24rem;margin:auto;padding:1rem">
<h2>Sleep Quality Predictor</h2>
<form id="f">{fields}<button>Predict</button></form>
<h3 id="result"></h3>
<script>
f.onsubmit = async (e) => {{
  e.preventDefault();
  const r = await fetch("/predict", {{method: "POST", headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify(Object.fromEntries(new FormData(f)))}});
  result.textContent = r.ok ? "Sleep quality: " + (await r.json()).sleep_quality : "Check your values";
}};
</script>"""
