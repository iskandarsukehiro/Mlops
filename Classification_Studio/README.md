# Classification Studio

A standalone professional Streamlit web application rebuilt from `textmining_class_app.py`. The original upload is preserved as `original_source.py` for reference; start the improved app with `app.py` or `run.py`.

## Features

- Compare Logistic Regression, Linear SVM, Random Forest, and Multinomial Naive Bayes.
- Use a single stratified holdout for every model, with optional training-only cross-validation.
- Learn vocabulary, IDF, and numeric scaling exclusively from training rows.
- Explore accuracy, macro/weighted F1, balanced accuracy, confusion matrices, and model errors.
- Inspect signed word contributions for linear classifiers; distinguish probabilities from SVM margins.
- Predict single text or batches from CSV, XLSX, PDF, and TXT; flag empty or unfamiliar inputs.
- Download CSV/XLSX results, experiment settings, comparisons, and a trained Python pipeline.
- Retain results across interface interactions and clear stale results when the workspace changes.

## Quick start

Use **Python 3.12 (64-bit)**. Python 3.12.16 was tested. Internet is needed for the initial Python dependency installation.

**Windows:** extract the whole folder, install Python 3.12 from [python.org](https://www.python.org/downloads/), then double-click `Start_Windows.bat`. It creates a virtual environment and installs missing base packages. Keep the console open while using the app.

**macOS / Linux:** open Terminal in this folder and run:

```bash
bash start_macos_linux.sh
```

**Manual setup (all systems):**

```bash
python -m venv .venv
```

Activate `.venv` with `.venv\Scripts\activate` on Windows Command Prompt, or `source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python run.py
```

Open **http://localhost:8501**. Stop with `Ctrl+C`. If the port is occupied:

```bash
python run.py --port 8601
```

You can also use `python -m streamlit run app.py --server.port 8501`. The `run.py` launcher works from any current directory; direct Streamlit commands should be run inside this app folder so its theme configuration is loaded.

## Data workflow

1. Start with the bundled **synthetic** support tickets, or open **Data workspace** and load CSV/Excel or a public HTTPS CSV URL.
2. Select the text column and a different label column. The first Excel worksheet is used.
3. Choose cleaning options and edit the draft table. Click **Apply workspace** to activate changes.
4. Inspect Overview, then open **Experiments**.
5. Review outputs and export what you want to keep. Results persist during the session, but uploads and trained runs are not saved to a database.

Cleaning preserves Unicode letters and offers English, Malay, combined, custom, or no stop-word removal. Missing values are removed before string conversion. Duplicate cleaned documents are consolidated. Conflicting labels on the same cleaned text must be corrected before training.

The demo is templated synthetic data for teaching, not a real benchmark. Its scores cannot establish real-world performance. CSV exports protect cells that look like spreadsheet formulas; an apostrophe may be added to a literal formula-like text.

Files must be smaller than 15 MB; table workspaces accept up to 20,000 rows. CSV URL loading is explicit, uses time/size limits, and rejects local/private destinations at every redirect. A hosted multiuser deployment should also enforce infrastructure-level egress restrictions against DNS rebinding.

Classification requires at least two classes and at least two unique documents per class. A test split must leave a training example for every class. All compared models use the same holdout rows. Optional cross-validation refits the full pipeline in each training fold. Choosing a model using the leaderboard is exploratory: evaluate on fresh data for a final performance claim.

Linear SVM margins are not probabilities. Other probability estimates are uncalibrated. The review threshold is a manual screening rule. Empty or out-of-vocabulary texts are not assigned an authoritative label. Explanations show linear model feature contributions; they are not causal explanations.

The downloaded `.joblib` contains a pipeline fitted on the training partition. Load it only if you trust the artifact, from this app folder with the same dependency versions:

```python
import joblib
bundle = joblib.load("trained_classifier.joblib")
pipeline = bundle["pipeline"]
print(pipeline.predict(["Please refund the duplicate payment."]))
```

## Deployment

A Docker configuration is included:

```bash
docker build -t classification-studio .
docker run --rm -p 8501:8501 classification-studio
```

Or deploy the folder to a Python host / Streamlit Community Cloud with `app.py` as the entry point and Python 3.12. This is a Python/Streamlit app and requires a running server; opening `app.py` as an HTML file will not run it. The app does not include account authentication. Use your host's access controls if the deployed workspace contains private data. The shared three-folder package includes Docker Compose to run all apps together on separate ports.

## Project files

| File / directory | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point |
| `classification_studio/app.py` | Page workflows and interactive controls |
| `classification_studio/engine.py` | Core modeling / retrieval logic |
| `classification_studio/text.py` | Unicode cleaning and fitted text features |
| `classification_studio/io_utils.py` | Bounded inputs and safe exports |
| `classification_studio/ui.py` | Shared visual components, bundled locally |
| `samples/` | Synthetic examples; no real personal records |
| `tests/` | Data, engine and Streamlit interaction checks |
| `.streamlit/config.toml` | App theme and upload limit |
| `requirements.txt` | Exact direct dependency versions used in testing |
| `run.py`, launchers | Local startup helpers |
| `Dockerfile` | Container deployment |

Each app is self-contained and has no dependency on its sibling folders.

## Validation

From this folder:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

**12 tests passed** on the tested Python 3.12 environment, including core behavior and Streamlit AppTest interactions. The shared delivery has 33 passing tests. These do not replace validation on your own data. Windows/macOS launchers and Docker configuration were inspected but not executed on those platforms. Optional RAG AI downloads and OCR are documented separately and were not run.

## Troubleshooting

- **No module named streamlit:** activate the environment and install `requirements.txt` with the same Python executable.
- **Only one class / very few documents:** choose a valid target column or add representative examples.
- **No terms remain:** lower minimum document frequency, remove fewer stop words, or check the text column.
- **Excel data is wrong:** export the desired worksheet as CSV or move it to the first worksheet.
- **PDF has no text:** it is probably scanned; run OCR first.
- **Results disappeared:** applying changed data, rebuilding the knowledge index, resetting the workspace, or ending the server session clears active results. Export them before doing so.

References: [Streamlit](https://docs.streamlit.io/) · [Scikit-learn data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html) · [Text clustering](https://scikit-learn.org/stable/auto_examples/text/plot_document_clustering.html) · [Sentence Transformers](https://www.sbert.net/).
