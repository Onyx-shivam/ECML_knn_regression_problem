import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "KNN-regression-problem.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

FEATURES = list(model.feature_names_in_)

# label, min, max, step, example (ranges come from the training data)
FIELDS = {
    "Square_Footage": ("Area (square feet)", 503, 4999, 1, 2850),
    "Num_Bedrooms": ("Bedrooms", 1, 5, 1, 3),
    "Num_Bathrooms": ("Bathrooms", 1, 3, 1, 2),
    "Year_Built": ("Year built", 1950, 2022, 1, 1987),
    "Lot_Size": ("Lot size", 0.5, 5, "any", 2.8),
    "Garage_Size": ("Garage size (cars)", 0, 2, 1, 1),
    "Neighborhood_Quality": ("Neighbourhood quality (1 to 10)", 1, 10, 1, 6),
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
  :root { --night:#1b1446; --violet:#4b2a85; --teal:#0f7c8c;
          --coral:#ff6b6b; --gold:#ffd166; --paper:#fdfbff; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { min-height:100vh; font-family:Sora,sans-serif; color:var(--paper);
         background:linear-gradient(140deg,var(--night),var(--violet) 55%,var(--teal)) fixed;
         display:grid; place-items:center; padding:32px 16px; }
  svg { position:fixed; inset:0; width:100%; height:100%; z-index:-1; }
  main { width:100%; max-width:640px; }
  h1 { font-size:clamp(2rem,6vw,3rem); line-height:1.15; }
  p.sub { margin:12px 0 28px; opacity:.85; line-height:1.6; }
  form { background:var(--paper); color:var(--night); border-radius:24px;
         padding:28px; box-shadow:0 24px 60px rgba(10,5,40,.45); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:18px; }
  label { display:block; font-size:.85rem; font-weight:600; margin-bottom:6px; overflow-wrap:anywhere; }
  input { width:100%; padding:12px 14px; font:inherit; border:2px solid #ddd6f3; border-radius:12px; }
  input:focus { outline:3px solid var(--gold); border-color:var(--violet); }
  button { width:100%; margin-top:24px; padding:15px; border:0; border-radius:14px; cursor:pointer;
           font:600 1.05rem Sora,sans-serif; background:var(--coral); color:var(--night); }
  button:hover { background:var(--gold); }
  .result, .error { margin-top:22px; padding:22px; border-radius:20px; color:var(--night); }
  .result { background:var(--gold); }
  .result strong { display:block; font-size:2.6rem; overflow-wrap:anywhere; }
  .error { background:#ffd9d9; }
</style>
</head>
<body>
<svg viewBox="0 0 1200 800" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
  <g stroke="#ffd166" stroke-opacity=".35" stroke-width="2">
    <path d="M170 190L90 90M170 190L290 120M170 190L110 320M1040 610L930 520M1040 610L1150 540M1040 610L990 730"/>
  </g>
  <g fill="#ffd166"><circle cx="90" cy="90" r="9"/><circle cx="290" cy="120" r="7"/><circle cx="110" cy="320" r="11"/>
    <circle cx="930" cy="520" r="9"/><circle cx="1150" cy="540" r="7"/><circle cx="990" cy="730" r="11"/></g>
  <g fill="#ff6b6b"><circle cx="170" cy="190" r="16"/><circle cx="1040" cy="610" r="16"/></g>
  <g fill="#fdfbff" fill-opacity=".25"><circle cx="420" cy="720" r="6"/><circle cx="1090" cy="130" r="8"/>
    <circle cx="880" cy="70" r="5"/><circle cx="60" cy="600" r="7"/><circle cx="330" cy="520" r="4"/></g>
</svg>
<main>
  <h1>House Price Predictor</h1>
  <p class="sub">Describe the house. The model averages the prices of the 5 most similar houses it has seen.</p>
  <form method="post">
    <div class="grid">
    {% for name in features %}
      <div>
        {% set f = fields[name] %}
        <label for="f{{ loop.index0 }}">{{ f[0] }}</label>
        <input id="f{{ loop.index0 }}" name="f{{ loop.index0 }}" type="number" min="{{ f[1] }}" max="{{ f[2] }}" step="{{ f[3] }}"
               placeholder="e.g. {{ f[4] }}" value="{{ values.get('f' ~ loop.index0, '') }}" required>
      </div>
    {% endfor %}
    </div>
    <button type="submit">Estimate price</button>
  </form>
  {% if result is not none %}<div class="result" role="status">Estimated price<strong>{{ result }}</strong></div>{% endif %}
  {% if error %}<div class="error" role="alert">{{ error }}</div>{% endif %}
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            row = [float(request.form[f"f{i}"]) for i in range(len(FEATURES))]
            data = pd.DataFrame([row], columns=FEATURES)
            value = model.predict(data).ravel()[0]
            result = f"{float(value):,.2f}"
        except Exception as exc:
            error = f"Could not predict. Check that every value is in the right format. Details: {exc}"
    return render_template_string(PAGE, features=FEATURES, fields=FIELDS, values=request.form,
                                  result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))