"""
Run this ONCE, with a working internet connection, from the project root:

    python download_model.py

It downloads all-MiniLM-L6-v2 and saves it into ./models/all-MiniLM-L6-v2
inside your project. After this, semantic_engine.py loads the model
straight from that folder and never touches the network again — so
`streamlit run app.py` and `python main.py` start in a couple of seconds.

Re-run this script only if you ever delete the models/ folder.
"""
import os

# This run (and only this run) is allowed to hit the network.
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
LOCAL_DIR = os.path.join(PROJECT_ROOT, "models", MODEL_NAME)


def main():
    if os.path.isdir(LOCAL_DIR) and os.listdir(LOCAL_DIR):
        print(f"Model already present at: {LOCAL_DIR}")
        print("Delete that folder first if you want to re-download.")
        return

    print(f"Downloading '{MODEL_NAME}' (~90MB, one-time only)...")
    model = SentenceTransformer(MODEL_NAME)

    os.makedirs(LOCAL_DIR, exist_ok=True)
    model.save(LOCAL_DIR)

    print(f"\nSaved to: {LOCAL_DIR}")
    print("Done. Future runs of app.py / main.py will load this from disk, fully offline.")


if __name__ == "__main__":
    main()  