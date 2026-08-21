import streamlit as st
import os
from agent import MovieRecommendationAgent
from semantic_engine import SemanticQueryEngine


@st.cache_resource(show_spinner="Loading semantic search model (first run only)...")
def load_semantic_engine(catalog_json):
    """
    Cached across the whole Streamlit session — the embedding model and the
    catalog's precomputed embeddings are only built once, even if the user
    clicks 'Reset Agent Memory' repeatedly. Reset should clear learned
    preferences, not force a multi-second model reload every time.
    """
    import json
    catalog = json.loads(catalog_json)
    return SemanticQueryEngine(catalog)

st.set_page_config(
    page_title="Agentic CineMatch",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    [data-testid="stSidebar"] {
        min-width: 360px;
        max-width: 360px;
        background-color: #0f131a;
    }
    
    .pill {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 6px;
        margin-bottom: 6px;
    }
    .pill-genre { background: rgba(59, 130, 246, 0.15); color: #60a5fa; border: 1px solid rgba(59, 130, 246, 0.3); }
    .pill-runtime { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
    .pill-rating { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
    .pill-tag { background: rgba(139, 92, 246, 0.15); color: #c084fc; border: 1px solid rgba(139, 92, 246, 0.3); }

    .score-banner {
        background: linear-gradient(90deg, #1e3a8a, #3b82f6);
        color: white;
        padding: 10px 16px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.95rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-top: 15px;
    }
    
    .xai-box {
        background: rgba(16, 185, 129, 0.08);
        border-left: 4px solid #10b981;
        padding: 12px 16px;
        border-radius: 4px;
        margin: 12px 0;
        font-size: 0.9rem;
    }

    .confidence-badge {
        margin-top: 8px;
        font-size: 0.85rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# 1. State Management
if "agent" not in st.session_state:
    # Load the catalog once to build the cached semantic engine from it
    import json as _json
    with open("data/movies.json", "r", encoding="utf-8") as _f:
        _catalog = _json.load(_f)
    shared_semantic_engine = load_semantic_engine(_json.dumps(_catalog, sort_keys=True))
    st.session_state.agent = MovieRecommendationAgent("data/movies.json", semantic_engine=shared_semantic_engine)
if "current_recommendation" not in st.session_state:
    st.session_state.current_recommendation = None
if "history" not in st.session_state:
    st.session_state.history = []
if "session_started" not in st.session_state:
    st.session_state.session_started = False
if "query_text" not in st.session_state:
    st.session_state.query_text = ""

agent = st.session_state.agent

# --- Sidebar ---
with st.sidebar:
    st.markdown("## ⚙️ **Preferences Engine**")
    st.caption("Define rules and constraints for the agent.")
    
    max_runtime = st.slider("⏱️ Max Runtime (Minutes)", min_value=80, max_value=200, value=180, step=5)
    
    all_genres = sorted(list({m["genre"] for m in agent.catalog}))
    disliked_genres = st.multiselect("🚫 Disliked Genres (Exclude)", options=all_genres)
    
    allowed_ratings = st.multiselect(
        "🔞 Age Ratings Allowed", 
        options=["PG", "PG-13", "R"], 
        default=["PG", "PG-13", "R"]
    )
    
    all_moods = sorted(list({tag for m in agent.catalog for tag in m["mood_tags"]}))
    selected_moods = st.multiselect("✨ Target Vibes / Moods", options=all_moods)

    st.write("")
    if st.button("🚀 Recommend Next Movie", use_container_width=True, type="primary"):
        st.session_state.session_started = True
        recs = agent.recommend(
            max_runtime=max_runtime,
            disliked_genres=disliked_genres,
            allowed_ratings=allowed_ratings,
            preferred_moods=selected_moods,
            query_text=st.session_state.query_text,
            top_n=1
        )
        st.session_state.current_recommendation = recs[0] if recs else None
        st.rerun()

    if st.button("🔄 Reset Agent Memory", use_container_width=True):
        st.session_state.agent = MovieRecommendationAgent(
            "data/movies.json", semantic_engine=agent.semantic_engine
        )
        st.session_state.current_recommendation = None
        st.session_state.history = []
        st.session_state.session_started = False
        st.session_state.query_text = ""
        st.rerun()

# --- Main Dashboard ---
st.markdown("# 🎬 **Agent-Based Recommender**")
st.markdown("*Autonomous agent applying hard constraints, similarity heuristics, and reinforcement learning.*")
st.write("")

# --- Semantic Query Box (Feature #6: embeddings / cosine similarity search) ---
st.markdown("### 🧬 Ask the Agent")
query_text = st.text_input(
    "",
    placeholder="e.g. 'something like Interstellar but shorter and less sad'",
    key="query_input"
)
if query_text != st.session_state.query_text:
    st.session_state.query_text = query_text

st.write("")
col_rec, col_mem = st.columns([1.3, 0.9], gap="large")

# --- Left Column: Recommendation Hero Card ---
with col_rec:
    st.subheader("🎯 Recommendation Display")

    if not st.session_state.session_started:
        st.info("👈 Set your preferences in the sidebar and click **'Recommend Next Movie'** to begin.")
        
    elif st.session_state.current_recommendation is None:
        st.warning("⚠️ **No matching movies found.** All matching candidates have been reviewed or excluded by your filters.")
        
    else:
        movie = st.session_state.current_recommendation
        votes = agent.get_votes(movie)
        score = agent.get_arbiter_score(movie)
        confidence = agent.get_confidence(movie)
        explanation = agent.get_explanation(movie, selected_moods)
        
        with st.container():
            card_col1, card_col2 = st.columns([1, 1.4], gap="medium")
            
            with card_col1:
                img_path = movie.get("image_url", "")
                if img_path and os.path.exists(img_path):
                    st.image(img_path, use_container_width=True)
                elif img_path.startswith("http"):
                    st.image(img_path, use_container_width=True)
                else:
                    st.info("Poster Preview")

            with card_col2:
                st.markdown(f"## {movie['title']}")
                st.markdown(f"**Director:** `{movie['director']}` &nbsp;|&nbsp; **Year:** `{movie['release_year']}`")
                
                # Badges
                st.markdown(f"""
                <div style="margin: 10px 0;">
                    <span class="pill pill-genre">🎭 {movie['genre']}</span>
                    <span class="pill pill-runtime">⏱️ {movie['runtime_min']} mins</span>
                    <span class="pill pill-rating">🔞 {movie['content_rating']}</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Mood Tags
                tags_html = "".join([f'<span class="pill pill-tag">#{t}</span>' for t in movie['mood_tags']])
                st.markdown(f"<div>{tags_html}</div>", unsafe_allow_html=True)
                
                # --- EXPLAINABLE AI (XAI) REASONING CALLOUT ---
                st.markdown(f"""
                <div class="xai-box">
                    💡 <b>Agent Decision Rationale:</b><br>{explanation}
                </div>
                """, unsafe_allow_html=True)

                # --- MULTI-AGENT VOTE BREAKDOWN (Feature #4) ---
                st.markdown("**🗳️ Agent Vote Breakdown:**")
                agent_labels = {
                    "genre": "🎬 GenreAgent",
                    "mood": "🎭 MoodAgent",
                    "novelty": "🎲 NoveltyAgent",
                    "semantic": "🧬 SemanticAgent",
                }
                for key, label in agent_labels.items():
                    st.progress(votes.get(key, 0.0), text=f"{label}: {votes.get(key, 0.0)}")

                # --- CONFIDENCE BADGE (Feature #2) ---
                conf_color = (
                    "#34d399" if confidence["pct"] >= 70
                    else "#fbbf24" if confidence["pct"] >= 30
                    else "#f87171"
                )
                st.markdown(f"""
                <div class="confidence-badge" style="color:{conf_color};">
                    🔎 <b>Confidence:</b> {confidence['label']} ({confidence['pct']}%)
                </div>
                """, unsafe_allow_html=True)

                # Score Metric Banner
                st.markdown(f"""
                <div class="score-banner">
                    <span>Agent Match Score</span>
                    <span style="font-size: 1.2rem;">{score} pts</span>
                </div>
                """, unsafe_allow_html=True)
                
                # Feedback Controls
                st.write("")
                st.markdown("**Train the Agent:**")
                f_col1, f_col2 = st.columns(2)
                
                with f_col1:
                    if st.button("👍 Like (+0.4)", use_container_width=True, type="primary"):
                        agent.register_feedback(movie, liked=True)
                        st.session_state.history.append({"title": movie["title"], "feedback": "Liked (+0.4)"})
                        
                        next_recs = agent.recommend(
                            max_runtime=max_runtime,
                            disliked_genres=disliked_genres,
                            allowed_ratings=allowed_ratings,
                            preferred_moods=selected_moods,
                            query_text=st.session_state.query_text,
                            top_n=1
                        )
                        st.session_state.current_recommendation = next_recs[0] if next_recs else None
                        st.rerun()

                with f_col2:
                    if st.button("👎 Dislike (-0.4)", use_container_width=True):
                        agent.register_feedback(movie, liked=False)
                        st.session_state.history.append({"title": movie["title"], "feedback": "Disliked (-0.4)"})
                        
                        next_recs = agent.recommend(
                            max_runtime=max_runtime,
                            disliked_genres=disliked_genres,
                            allowed_ratings=allowed_ratings,
                            preferred_moods=selected_moods,
                            query_text=st.session_state.query_text,
                            top_n=1
                        )
                        st.session_state.current_recommendation = next_recs[0] if next_recs else None
                        st.rerun()

# --- Right Column: Agent Learning State Visualizer ---
with col_mem:
    st.subheader("🧠 Agent Memory & Weights")
    
    memory = agent.get_memory_snapshot()
    
    if not memory:
        st.info("Memory is currently at baseline ($1.0$). Submit feedback on suggestions to watch the agent adapt its weights.")
    else:
        for category, weights in memory.items():
            st.markdown(f"##### **{category.capitalize()} Weights**")
            for key, val in weights.items():
                col_k, col_v = st.columns([1.5, 2.5])
                with col_k:
                    st.write(f"**{key}**")
                with col_v:
                    norm_val = min(max(val / 3.0, 0.05), 1.0)
                    st.progress(norm_val, text=f"Weight: {val}")

    if st.session_state.history:
        st.divider()
        st.subheader("📜 Session Audit Log")
        for item in reversed(st.session_state.history[-5:]):
            st.caption(f"• **{item['title']}** → `{item['feedback']}`")