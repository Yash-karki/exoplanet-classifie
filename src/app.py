from flask import Flask, render_template_string, request
import pickle
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')

# Load the model
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

# Actual feature names from train_model.py
FEATURES = [
    'koi_period', 'koi_time0bk', 'koi_impact', 'koi_duration', 'koi_depth',
    'koi_prad', 'koi_teq', 'koi_insol', 'koi_model_snr', 'koi_tce_plnt_num',
    'koi_tce_delivname', 'koi_steff', 'koi_slogg', 'koi_srad', 'ra', 'dec',
    'koi_kepmag', 'koi_fittype', 'koi_score'
]

TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Exoplanet Classifier</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background: #f8fafc; }
        .container { max-width: 600px; margin-top: 40px; }
        .card { box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
        .btn-primary { background: linear-gradient(90deg, #4f8cff 0%, #38c6ff 100%); border: none; }
        .result-card { background: #e3f2fd; }
    </style>
</head>
<body>
    <div class="container">
        <h2 class="mb-4 text-center">Exoplanet Classifier</h2>
        <form method="POST" enctype="multipart/form-data" class="card p-4 mb-4">
            <h5>Enter Features</h5>
            {% for feature in features %}
                <div class="mb-3">
                    <label class="form-label">{{ feature }}</label>
                    <input type="number" step="any" class="form-control" name="{{ feature }}" required>
                </div>
            {% endfor %}
            <button type="submit" class="btn btn-primary w-100">Classify</button>
            <hr>
            <h5>Or Upload CSV</h5>
            <input type="file" name="csv_file" class="form-control mb-3">
        </form>
        {% if result %}
        <div class="card result-card p-3 mb-3">
            <h5 class="text-success">Prediction Result</h5>
            <p>{{ result }}</p>
        </div>
        {% endif %}
        {% if table %}
        <div class="card result-card p-3">
            <h5 class="text-success">Batch Predictions</h5>
            {{ table|safe }}
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    table = None
    if request.method == 'POST':
        # CSV upload
        if 'csv_file' in request.files and request.files['csv_file'].filename != '':
            csv_file = request.files['csv_file']
            df = pd.read_csv(csv_file)
            preds = model.predict(df)
            df['Prediction'] = preds
            table = df.to_html(classes='table table-striped', index=False)
        else:
            # Single prediction
            input_data = [float(request.form[feat]) for feat in FEATURES]
            pred = model.predict([input_data])[0]
            result = f"Predicted class: {pred}"
    return render_template_string(TEMPLATE, features=FEATURES, result=result, table=table)

if __name__ == '__main__':
    app.run(debug=True)