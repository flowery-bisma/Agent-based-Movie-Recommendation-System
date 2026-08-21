# 🎬 Agentic CineMatch — Agent-Based Movie Recommendation System

An autonomous, agentic recommendation system built in Python and Streamlit. The agent reasons over explicit user constraints, scores candidates through multiple independent specialist agents, retrieves matches by real semantic meaning (not keywords), and adapts its internal preference weights in real time through a reinforcement-style feedback loop.

---

## 📌 Project Overview

Traditional recommenders rely on static, precomputed matrices. Agentic CineMatch instead runs a continuous **agentic control loop**:

```
Perception → Decision (Filter & Score) → Action → Learning (Feedback Adaptation)
```

| Stage | What happens |
|---|---|
| **Perception** | Reads explicit constraints from the UI — runtime ceiling, disliked genres, allowed age ratings, target moods — plus any free-text query. |
| **Hard-Rule Filtering** | Prunes the catalog on strict criteria: runtime, excluded genres, allowed ratings, and previously seen titles. |
| **Multi-Agent Scoring** | Four independent specialist agents score every remaining candidate; an Arbiter blends their votes into one final ranked score. |
| **Adaptive Feedback Loop** | A 👍 (+0.4) or 👎 (−0.4) signal updates learned weights for that movie's genre, director, and mood tags — shaping every future recommendation. |

---

## 🧠 How the Agent Thinks

**Multi-Agent Scoring** — instead of one black-box number, four specialists vote independently:
- 🎬 **GenreAgent** — learned genre affinity
- 🎭 **MoodAgent** — match against requested vibes
- 🎲 **NoveltyAgent** — rewards under-explored genres/directors/moods, guarding against a filter bubble
- 🧬 **SemanticAgent** — meaning-based match to a free-text query

An **Arbiter** combines the four votes (weighted) into a single 0–10 match score.

**Real Semantic Search** — free-text queries like *"something like Interstellar but shorter and less sad"* are embedded with a sentence-transformer model (`all-MiniLM-L6-v2`), compared against pre-embedded movie plot summaries via cosine similarity, and layered with lightweight regex parsing for runtime shifts (*"shorter"*) and mood direction (*"less sad"*).

**Explainable AI (XAI)** — every recommendation ships with a plain-language rationale: which learned preferences, requested moods, and semantic matches drove the pick — not just a score.

**Confidence Modeling** — a live badge ("Still learning your taste" → "High confidence") reflects how much feedback the agent has actually collected on a given movie's attributes.

---

## 🏗️ System Architecture

```text
agentic-movie-recommender/
│
├── data/
│   └── movies.json            # Knowledge base (metadata, tags, local asset paths)
│
├── assets/                    # Offline movie posters
│   ├── movie_1.jpg
│   └── ...
│
├── models/
│   └── all-MiniLM-L6-v2/      # Locally cached embedding model (offline inference)
│
├── recommender_logic.py       # Algorithmic engine — hard filtering & multi-attribute scoring
├── agent.py                   # Autonomous agent controller — memory state, feedback updates
├── semantic_engine.py         # Embedding-based semantic search (mini-RAG retrieval)
├── app.py                     # Streamlit web app & real-time memory visualizer
├── main.py                    # Interactive command-line interface (CLI)
├── download_model.py          # One-time script to cache the embedding model locally
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```

---

## ⚙️ Tech Stack

| Layer | Tool |
|---|---|
| UI / App | Streamlit |
| Agent logic | Pure Python (custom multi-agent scoring engine) |
| Semantic search | `sentence-transformers` (`all-MiniLM-L6-v2`), cosine similarity |
| Numerical ops | NumPy |
| Data | Local JSON knowledge base |

---

## 🚀 Getting Started

### 1. Clone & install dependencies
```bash
git clone <your-repo-url>
cd agentic-movie-recommender
pip install -r requirements.txt
```

### 2. Cache the embedding model locally (one-time, needs internet)
```bash
python download_model.py
```
This saves `all-MiniLM-L6-v2` into `models/` so the app loads it from disk — fully offline — on every future run, instead of re-checking the network each time.

### 3. Run the app
```bash
streamlit run app.py
```

### Prefer the terminal?
A full CLI version with the same agent logic is available:
```bash
python main.py
```

---

## 🎮 Using the App

1. Set constraints in the sidebar — max runtime, disliked genres, allowed ratings, target moods.
2. (Optional) Type a free-text vibe — *"a gritty detective story set in the rain"*.
3. Click **Recommend Next Movie**.
4. Review the pick: poster, tags, agent vote breakdown, rationale, and confidence badge.
5. Train the agent — **👍 Like** or **👎 Dislike** — and watch the weights panel and confidence score update live.
6. **Reset Agent Memory** at any point to return to a clean baseline.

---

