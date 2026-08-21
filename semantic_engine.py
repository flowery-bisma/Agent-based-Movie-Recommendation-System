import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer

# Once the model has been downloaded once, skip the network check on every
# subsequent run — this is what makes `streamlit run app.py` slow every time
# otherwise, since sentence-transformers pings the Hub to check for updates
# even when the files are already cached locally.
_MODEL_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
if os.path.isdir(_MODEL_CACHE_DIR) and any(
    "all-MiniLM-L6-v2" in name for name in os.listdir(_MODEL_CACHE_DIR)
):
    os.environ["HF_HUB_OFFLINE"] = "1"


class SemanticQueryEngine:
    """
    Mini-RAG style semantic search:
      1. Embed every movie's plot 'overview' (+ mood tags) into a dense vector
         using a real sentence-embedding model (all-MiniLM-L6-v2).
      2. Embed the user's free-text query the same way.
      3. Retrieve movies by cosine similarity between query and movie vectors.

    This is the same retrieval pattern used in RAG pipelines (embed knowledge
    base -> embed query -> cosine similarity -> retrieve top matches), just
    applied to a movie catalog instead of documents.

    Runtime/mood adjustments (e.g. "shorter", "less sad") are parsed
    separately with lightweight regex rules and layered on top of the
    embedding-based retrieval — they don't get baked into the vector itself.
    """

    MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, runs locally/offline after first download

    MOOD_SYNONYMS = {
        "sad": ["emotional", "dark", "gripping"],
        "happy": ["colorful", "charming", "inspiring", "hilarious"],
        "scary": ["creepy", "dark", "intense"],
        "funny": ["witty", "hilarious", "quirky"],
        "slow": ["thought-provoking", "psychological"],
        "fast": ["thrilling", "energetic", "intense"],
        "complex": ["mind-bending", "psychological", "thought-provoking"],
        "simple": ["charming", "nostalgic"],
        "violent": ["violent", "intense", "dark"],
    }

    RUNTIME_STEP = 25  # minutes shifted per "shorter"/"longer" mention

    def __init__(self, catalog):
        self.catalog = catalog
        self.documents = [self._movie_to_doc(m) for m in catalog]

        try:
            self.model = SentenceTransformer(self.MODEL_NAME)
            self.doc_embeddings = self.model.encode(
                self.documents, convert_to_numpy=True, normalize_embeddings=True
            )
            self.available = True
        except Exception as e:
            # Model failed to load (e.g. no internet on first run). Degrade
            # gracefully instead of crashing the whole app — semantic search
            # simply returns neutral scores until the model can load.
            print(f"[SemanticQueryEngine] Embedding model unavailable, "
                  f"semantic search disabled for this session: {e}")
            self.model = None
            self.doc_embeddings = None
            self.available = False

    @staticmethod
    def _movie_to_doc(movie):
        """
        Builds the text that gets embedded for each movie: the actual plot
        overview carries most of the semantic meaning, mood tags are appended
        to reinforce tone/vibe words that a short overview might not use.
        """
        overview = movie.get("overview", "")
        moods = " ".join(movie.get("mood_tags", []))
        return f"{overview} Tone: {moods}."

    def _find_reference_movie(self, text):
        text_lower = text.lower()
        for movie in self.catalog:
            if movie["title"].lower() in text_lower:
                return movie
        return None

    def parse_query(self, text):
        """Turns free text into an embedding-ready query string + structured deltas."""
        text_lower = text.lower()
        reference_movie = self._find_reference_movie(text)

        runtime_delta = 0
        if re.search(r"\b(shorter|quicker|shorten|less time)\b", text_lower):
            runtime_delta = -self.RUNTIME_STEP
        elif re.search(r"\b(longer|epic|lengthier)\b", text_lower):
            runtime_delta = self.RUNTIME_STEP

        boost_moods, penalize_moods = [], []
        for key, related_tags in self.MOOD_SYNONYMS.items():
            if re.search(rf"\bless {key}\b", text_lower) or re.search(rf"\bnot {key}\b", text_lower):
                penalize_moods.extend(related_tags)
            elif re.search(rf"\bmore {key}\b", text_lower) or re.search(rf"\b{key}\b", text_lower):
                boost_moods.extend(related_tags)

        # The query text itself is the primary embedding signal. If the user
        # referenced a real title, blend in that movie's own overview so
        # "like Interstellar but..." pulls toward similar plots/tone.
        query_parts = [text]
        if reference_movie:
            query_parts.append(self._movie_to_doc(reference_movie))

        return {
            "query_doc": " ".join(query_parts),
            "runtime_delta": runtime_delta,
            "boost_moods": list(set(boost_moods)),
            "penalize_moods": list(set(penalize_moods)),
            "reference_movie": reference_movie,
        }

    def similarity_scores(self, query_doc):
        """Returns {movie_id: cosine_similarity} for every catalog movie."""
        if not self.available:
            return {m["id"]: 0.0 for m in self.catalog}

        query_embedding = self.model.encode(
            [query_doc], convert_to_numpy=True, normalize_embeddings=True
        )
        # embeddings are normalized, so dot product == cosine similarity
        sims = np.dot(self.doc_embeddings, query_embedding[0])
        return {self.catalog[i]["id"]: float(sims[i]) for i in range(len(self.catalog))}