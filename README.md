# CNN-LSTM Behaviour-Based Malware Detection (Synthetic Prototype)

## Important scope and safety note
This is an academic prototype for synthetic API-call token sequences only. It does not upload, inspect, or execute executable files and is not a production antivirus product. Do not use it to make security decisions.

## Run in a separate browser tab
1. Install Python 3.10+.
2. Open a terminal in this folder.
3. Run `python -m pip install -r requirements.txt`.
4. Run `python -m streamlit run app.py`.
5. Streamlit prints a local URL (normally `http://localhost:8501`) and opens the interface in your browser. You can open that URL in a separate tab.

On Windows, `run_app.bat` performs steps 3–4.

## Reproduce the experiment
Run `python train_model.py`. The script trains the NumPy CNN-LSTM and writes `model_artifact.pkl` and `run_metrics.json` on demand. These are generated outputs, not pre-existing repository evidence.

## Notebook
`Malware_Detection_Hybrid_CNN_LSTM_Colab.ipynb` is supplied separately in the final package root. Run its cells from top to bottom in Google Colab or Jupyter.

## Model and dataset facts
- 1,200 locally generated sequences: 600 benign and 600 malicious.
- Seed: 42. One global permutation is applied; slices are 840 train, 120 validation, 240 test. The code does not perform stratified splitting.
- Fixed vocabulary: 42 entries including padding; sequence length 24.
- IDF weighting is computed from training data. Despite the original function name `compute_tfidf_weights`, no term-frequency factor is calculated.
- Architecture: 16-dimensional embedding, 1D convolution with 16 filters and kernel width 3, LSTM with 16 units, 2-class Softmax.
- Exact-sequence duplicate pattern overlaps were found across partitions (6, 5, and 3 unique patterns for train-validation, train-test, and validation-test respectively).

## Repository
https://github.com/muhammadmudassar105/Final-Year-Project
Assessed revision/commit hash was not supplied in the materials available for this package. Record the exact commit hash in the report after confirming it on GitHub; do not guess it.
