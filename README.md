# ECG Classifier

Research demo for multi-head ECG classification using extracted signal features and classical machine-learning models. The web app uses a React frontend and a FastAPI inference backend. It does not require a database; results stay in the browser session.

## Project layout

```text
web/
  frontend/   React + TypeScript + Vite application and example inputs
  backend/    FastAPI inference API
ml/
  src/        preprocessing and feature extraction modules imported by the API
  scripts/    feature extraction helpers imported by the API
  configs/    filter configuration
  checkpoints/ six selected model bundles used by the model registry
```

The demo input is a real 10-second PTB-XL ECG record from the M4 training partition, included at `web/frontend/examples/`. The backend uses this bundled sample for the demo, so the full ECG datasets and split manifest are not needed to run the web app.

## Requirements

- Python 3.10 or newer
- Node.js 20 or newer (npm is included)
- The six model files referenced by `web/backend/config/model_registry.json`

The root `.gitignore` excludes raw/processed datasets, generated reports, local environments, and unused checkpoints. It allows the six runtime model bundles through so the web demo can load its models. Keep the `ml/src/`, `ml/scripts/`, and `ml/configs/filter_config.yaml` files: the API imports the existing filter and ECG feature extraction implementation from them.

## Run the backend

Open a terminal at the repository root and run:

```powershell
cd web/backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Check `http://localhost:8000/api/health`. Interactive API documentation is available at `http://localhost:8000/docs`.

## Run the frontend

Open a second terminal at the repository root:

```powershell
cd web/frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. The frontend uses `http://localhost:8000` by default. To use another API address, create `web/frontend/.env` from `.env.example` and set `VITE_API_BASE_URL` before starting Vite.

## Try the example inputs

- ECG signal CSV: `web/frontend/examples/ecg_signal_ptbxl_00002_hr_training.csv`
- Extracted feature JSON: `web/frontend/examples/ecg_features_ptbxl_00002_hr_training.json`

The CSV contains 5,000 samples for each of 12 leads at 500 Hz, in mV. The JSON contains 168 extracted features for each supported filter condition (F0, F1, F2); unavailable waveform measurements are represented as `null`.

## Data attribution

The bundled demo waveform is a 10-second excerpt from PTB-XL record `00002_hr`, included in modified CSV form. PTB-XL is distributed under [CC BY 4.0](https://physionet.org/content/ptb-xl/1.0.2/view-license/); retain this attribution and license notice when redistributing the sample. Cite Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data (2020), [doi:10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6), and the [PhysioNet PTB-XL dataset page](https://physionet.org/content/ptb-xl/1.0.2/).

## Model selection and limitations

Each classification head is routed to the model/filter condition recorded in `web/backend/config/model_registry.json`. The registry prioritizes training class coverage and validation performance; test metrics are reported for context and are not used for model selection. Classes unsupported by a model’s training data are not predicted.

This is a research demonstration, not a medical device or clinical diagnosis. The spaceflight edge-AI description is a deployment concept; inference has not been validated on flight-qualified spacecraft hardware. The NASA/astronaut HRV panel provides research context and does not calculate an astronaut’s individual arrhythmia risk.
