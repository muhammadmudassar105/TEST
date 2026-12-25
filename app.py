import streamlit as st
import numpy as np
from model_core import build_and_train, API_VOCAB, TOKEN_TO_ID

st.set_page_config(page_title="CNN-LSTM Malware Behaviour Demo", page_icon="🛡️", layout="wide")
st.title("Behaviour-Based Malware Detection")
st.caption("BSIT FYP-2 prototype | Hybrid 1D-CNN + LSTM | Synthetic API-sequence demonstration")
st.warning("Research prototype only. This application does not accept, open, upload, or execute EXE/DLL files. It is not a production antivirus tool. The model was trained and tested on locally generated synthetic sequences; its scores do not establish real-world malware detection performance.")

@st.cache_resource(show_spinner="Training the reproducible synthetic-data model (CPU)...")
def get_model():
    return build_and_train()

model, split_data, history, metrics = get_model()
X_train,y_train,X_val,y_val,X_test,y_test,fam_test = split_data

c1,c2,c3,c4=st.columns(4)
c1.metric("Held-out cases", metrics["n_test"])
c2.metric("Accuracy (synthetic split)", f'{metrics["accuracy"]*100:.2f}%')
c3.metric("False positives", metrics["fp"])
c4.metric("False negatives", metrics["fn"])
st.subheader("Confusion matrix")
st.table({"": ["Actual benign","Actual malicious"],
          "Predicted benign": [metrics["tn"],metrics["fn"]],
          "Predicted malicious": [metrics["fp"],metrics["tp"]]})
st.caption("The 100% result is limited by synthetic data and exact-sequence overlap between partitions. See the report's limitations and Chapter 6.")

st.subheader("Try a synthetic API-call sequence")
st.write("Select API tokens from the vocabulary. A demonstration sequence is pre-filled; this is not a file scanner.")
default = ["HeapAlloc","GetClientRect","BeginPaint","EndPaint","DrawTextW","HeapFree",
           "FindFirstFileW","ReadFile","CloseHandle"]
chosen = st.multiselect("API calls (ordered)", options=API_VOCAB[1:], default=default)
if st.button("Classify synthetic sequence", type="primary"):
    if not chosen:
        st.error("Select at least one API token.")
    else:
        ids=[TOKEN_TO_ID[t] for t in chosen[:24]]
        if len(ids)<24: ids += [0]*(24-len(ids))
        x=np.asarray([ids],dtype=np.int32)
        probs,_=model.forward_cache(x)
        p=float(probs[0,1])
        label="MALICIOUS-like pattern" if p>=0.5 else "BENIGN-like pattern"
        st.subheader(label)
        st.metric("Model output for synthetic sequence", f"{p*100:.2f}% malicious-class probability")
        st.info("This is a model score on a manually assembled synthetic token sequence, not a verified verdict about a real executable.")

with st.expander("Experiment details"):
    st.write("Vocabulary:", len(API_VOCAB), "tokens; fixed sequence length: 24; embedding dimension: 16.")
    st.write("Architecture: Embedding × IDF weights → 1D convolution (16 filters, kernel 3) → LSTM (16 units) → 2-class Softmax.")
    st.write("Dataset: 1,200 generated sequences (600 benign, 600 malicious); seed 42; sequential slices 840/120/240 after one shuffle.")
    st.write("Exact duplicate pattern overlap found: train–validation 6; train–test 5; validation–test 3 unique sequence patterns.")
