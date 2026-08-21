import json
import os
from recommender_logic import RecommendationEngine, MultiAgentScorer
from semantic_engine import SemanticQueryEngine

class MovieRecommendationAgent:
    def __init__(self, catalog_path="data/movies.json", semantic_engine=None):
        if not os.path.isabs(catalog_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            catalog_path = os.path.join(base_dir, catalog_path)

        with open(catalog_path, "r", encoding="utf-8") as file:
            self.catalog = json.load(file)

        self.seen_movie_ids = set()
        self.learned_weights = {
            "genres": {},
            "directors": {},
            "mood_tags": {}
        }
        # counts how many times feedback touched each attribute -> confidence score
        self.feedback_counts = {"genres": {}, "directors": {}, "mood_tags": {}}

        self.engine = RecommendationEngine()
        # Reuse a pre-built (cached) semantic engine if one is passed in, so
        # resetting agent memory doesn't force a full model reload every time.
        self.semantic_engine = semantic_engine if semantic_engine is not None else SemanticQueryEngine(self.catalog)

        self.last_similarity_lookup = None
        self.last_query_parse = None
        self.last_votes = {}
        self.last_scores = {}

    def _adjust_weight(self, category, key, delta):
        current = self.learned_weights[category].get(key, 1.0)
        self.learned_weights[category][key] = max(0.1, round(current + delta, 2))
        self.feedback_counts[category][key] = self.feedback_counts[category].get(key, 0) + 1

    def recommend(self, max_runtime=None, disliked_genres=None, allowed_ratings=None,
                  preferred_moods=None, query_text=None, top_n=1):

        effective_runtime = max_runtime
        effective_moods = list(preferred_moods or [])
        similarity_lookup = None

        if query_text and query_text.strip():
            parsed = self.semantic_engine.parse_query(query_text)
            self.last_query_parse = parsed
            similarity_lookup = self.semantic_engine.similarity_scores(parsed["query_doc"])
            self.last_similarity_lookup = similarity_lookup

            if parsed["runtime_delta"] and effective_runtime:
                effective_runtime = max(60, effective_runtime + parsed["runtime_delta"])
            effective_moods = list(set(effective_moods + parsed["boost_moods"]))
        else:
            self.last_query_parse = None
            self.last_similarity_lookup = None

        candidates = self.engine.filter_candidates(
            catalog=self.catalog,
            seen_ids=self.seen_movie_ids,
            max_runtime=effective_runtime,
            disliked_genres=disliked_genres,
            allowed_ratings=allowed_ratings
        )

        if not candidates:
            return []

        # soft-penalize movies carrying moods the user explicitly asked to avoid
        if self.last_query_parse and self.last_query_parse["penalize_moods"]:
            penalize = set(self.last_query_parse["penalize_moods"])
            filtered = [c for c in candidates if not (set(c["mood_tags"]) & penalize)]
            candidates = filtered or candidates

        scored = []
        for m in candidates:
            votes, arbiter_score = MultiAgentScorer.evaluate(
                m, effective_moods, self.learned_weights, similarity_lookup
            )
            scored.append((m, votes, arbiter_score))

        scored.sort(key=lambda x: x[2], reverse=True)
        top = scored[:top_n]

        self.last_votes = {m["id"]: v for m, v, s in top}
        self.last_scores = {m["id"]: s for m, v, s in top}

        return [m for m, v, s in top]

    def get_votes(self, movie):
        return self.last_votes.get(movie["id"], {})

    def get_arbiter_score(self, movie):
        return self.last_scores.get(movie["id"], 0.0)

    def get_explanation(self, movie, preferred_moods=None):
        base = self.engine.generate_explanation(movie, preferred_moods, self.learned_weights)
        if self.last_similarity_lookup:
            sim = self.last_similarity_lookup.get(movie["id"], 0)
            if sim > 0.15:
                base += f" It also semantically matches your query (similarity: {round(sim, 2)})."
        return base

    def get_confidence(self, movie):
        counts = [
            self.feedback_counts["genres"].get(movie["genre"], 0),
            self.feedback_counts["directors"].get(movie["director"], 0),
        ] + [self.feedback_counts["mood_tags"].get(t, 0) for t in movie["mood_tags"]]
        total = sum(counts)
        pct = min(100, round((total / 5) * 100))  # 5+ relevant feedback events = full confidence
        if pct < 30:
            label = "Still learning your taste"
        elif pct < 70:
            label = "Getting to know you"
        else:
            label = "High confidence"
        return {"pct": pct, "label": label}

    def register_feedback(self, movie, liked=True):
        self.seen_movie_ids.add(movie["id"])
        delta = 0.4 if liked else -0.4
        self._adjust_weight("genres", movie["genre"], delta)
        self._adjust_weight("directors", movie["director"], delta)
        for tag in movie["mood_tags"]:
            self._adjust_weight("mood_tags", tag, delta)

    def get_memory_snapshot(self):
        snapshot = {}
        for category, weights in self.learned_weights.items():
            active = {k: v for k, v in weights.items() if v != 1.0}
            if active:
                snapshot[category] = active
        return snapshot