"""Train and evaluate the synthetic-data CNN-LSTM experiment."""
import json, pickle
from pathlib import Path
from model_core import build_and_train
ROOT=Path(__file__).resolve().parent
def main():
    model, data, history, metrics=build_and_train()
    with open(ROOT/"model_artifact.pkl","wb") as f:
        pickle.dump(model,f)
    report={"metrics":metrics,"history":history,
            "note":"Synthetic-data experiment only; exact duplicate sequences exist across partitions."}
    (ROOT/"run_metrics.json").write_text(json.dumps(report,indent=2))
    print("Training completed.")
    print(json.dumps(metrics,indent=2))
    print("Saved model_artifact.pkl and run_metrics.json")
if __name__=="__main__": main()
