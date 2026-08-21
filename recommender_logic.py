class RecommendationEngine:
    """
    Algorithmic component: handles candidate filtering against hard constraints,
    calculates multi-attribute similarity/relevance scores, and generates XAI explanations.
    """

    @staticmethod
    def filter_candidates(catalog, seen_ids, max_runtime=None, disliked_genres=None, allowed_ratings=None):
        disliked_genres = [g.lower() for g in (disliked_genres or [])]
        allowed_ratings = allowed_ratings or []

        candidates = []
        for movie in catalog:
            if movie["id"] in seen_ids:
                continue
            if max_runtime and movie["runtime_min"] > max_runtime:
                continue
            if movie["genre"].lower() in disliked_genres:
                continue
            if allowed_ratings and movie["content_rating"] not in allowed_ratings:
                continue
            candidates.append(movie)

        return candidates

    @staticmethod
    def calculate_score(movie, preferred_moods, learned_weights):
        preferred_moods = [m.lower() for m in (preferred_moods or [])]
        score = 0.0

        genre_w = learned_weights["genres"].get(movie["genre"], 1.0)
        director_w = learned_weights["directors"].get(movie["director"], 1.0)
        score += genre_w * 1.5
        score += director_w * 2.0

        for tag in movie["mood_tags"]:
            tag_w = learned_weights["mood_tags"].get(tag, 1.0)
            if tag.lower() in preferred_moods:
                score += tag_w * 3.0
            else:
                score += tag_w * 0.8

        return round(score, 2)

    @staticmethod
    def generate_explanation(movie, preferred_moods, learned_weights):
        """
        Explainable AI (XAI) Component:
        Analyzes the highest-weighted attributes that contributed to the recommendation.
        """
        reasons = []
        preferred_moods_lower = [m.lower() for m in (preferred_moods or [])]

        # Check for learned affinity boosts
        dir_w = learned_weights["directors"].get(movie["director"], 1.0)
        if dir_w > 1.0:
            reasons.append(f"previously upvoted **{movie['director']}** films (Weight: {dir_w})")

        genre_w = learned_weights["genres"].get(movie["genre"], 1.0)
        if genre_w > 1.0:
            reasons.append(f"high preference for **{movie['genre']}** (Weight: {genre_w})")

        # Check for matching requested moods
        matched_moods = [t for t in movie["mood_tags"] if t.lower() in preferred_moods_lower]
        if matched_moods:
            mood_str = ", ".join([f"#{m}" for m in matched_moods])
            reasons.append(f"matches requested vibe {mood_str}")

        # Check for learned tag weights
        boosted_tags = [
            t for t in movie["mood_tags"]
            if t.lower() not in preferred_moods_lower and learned_weights["mood_tags"].get(t, 1.0) > 1.0
        ]
        if boosted_tags:
            reasons.append(f"learned affinity for #{boosted_tags[0]}")

        if not reasons:
            return f"Matches baseline criteria for **{movie['genre']}** within your runtime limits."

        return "Recommended because you " + " and ".join(reasons) + "."
    

class MultiAgentScorer:
    """
    Splits the single blended score into independent specialist agents,
    then an ArbiterAgent blends their votes. Each vote is normalized to 0-1
    so they can be plotted as a bar breakdown in the UI.
    """

    ARBITER_WEIGHTS = {
        "genre": 0.25,
        "mood": 0.30,
        "novelty": 0.15,
        "semantic": 0.30,  # neutral (0.5) when no free-text query is active
    }

    @staticmethod
    def _normalize(value, max_value):
        return round(min(max(value / max_value, 0.0), 1.0), 2)

    @staticmethod
    def score_genre_agent(movie, learned_weights):
        w = learned_weights["genres"].get(movie["genre"], 1.0)
        return MultiAgentScorer._normalize(w, 3.0)

    @staticmethod
    def score_mood_agent(movie, preferred_moods, learned_weights):
        preferred_moods = [m.lower() for m in (preferred_moods or [])]
        total, count = 0.0, 0
        for tag in movie["mood_tags"]:
            tag_w = learned_weights["mood_tags"].get(tag, 1.0)
            total += tag_w * (2.0 if tag.lower() in preferred_moods else 1.0)
            count += 1
        avg = total / count if count else 1.0
        return MultiAgentScorer._normalize(avg, 4.0)

    @staticmethod
    def score_novelty_agent(movie, learned_weights):
        """Rewards movies the agent knows LITTLE about — anti filter-bubble."""
        tracked = [
            learned_weights["genres"].get(movie["genre"], 1.0),
            learned_weights["directors"].get(movie["director"], 1.0),
        ] + [learned_weights["mood_tags"].get(t, 1.0) for t in movie["mood_tags"]]
        familiarity = sum(abs(w - 1.0) for w in tracked) / len(tracked)
        return round(1.0 - min(familiarity, 1.0), 2)

    @staticmethod
    def score_semantic_agent(movie, similarity_lookup):
        if not similarity_lookup:
            return 0.5  # neutral vote when no query text was given
        sim = similarity_lookup.get(movie["id"], 0.0)
        return MultiAgentScorer._normalize(sim, 0.6)  # TF-IDF sims rarely exceed ~0.6

    @classmethod
    def evaluate(cls, movie, preferred_moods, learned_weights, similarity_lookup=None):
        votes = {
            "genre": cls.score_genre_agent(movie, learned_weights),
            "mood": cls.score_mood_agent(movie, preferred_moods, learned_weights),
            "novelty": cls.score_novelty_agent(movie, learned_weights),
            "semantic": cls.score_semantic_agent(movie, similarity_lookup),
        }
        arbiter_score = sum(votes[k] * cls.ARBITER_WEIGHTS[k] for k in votes)
        return votes, round(arbiter_score * 10, 2)  # scaled to ~0-10 to match old UI