from agent import MovieRecommendationAgent

def print_divider():
    print("-" * 55)

def display_agent_memory(agent):
    """Displays how the agent has adapted its preference weights."""
    memory = agent.get_memory_snapshot()
    if not memory:
        print("\n🧠 Agent Memory: Baseline (all weights neutral at 1.0)")
        return

    print("\n🧠 Agent Learned Weights (Memory Snapshot):")
    for category, weights in memory.items():
        weight_str = ", ".join([f"{k}: {v}" for k, v in weights.items()])
        print(f"   • {category.capitalize()}: {weight_str}")

def run_recommender():
    agent = MovieRecommendationAgent("data/movies.json")
    
    print("=" * 55)
    print("🎬  WELCOME TO THE AGENTIC MOVIE RECOMMENDER  🎬")
    print("=" * 55)

    # 1. Perception Phase: Gathering User Constraints & Preferences
    print("\n[Step 1: Set Your Preferences]")
    
    # Runtime input
    runtime_str = input("👉 Max runtime in minutes (e.g. 130, or press Enter for any): ").strip()
    max_runtime = int(runtime_str) if runtime_str.isdigit() else None

    # Disliked genres
    disliked_str = input("👉 Disliked genres to exclude (comma-separated, or Enter to skip): ").strip()
    disliked_genres = [g.strip() for g in disliked_str.split(",") if g.strip()]

    # Ratings filter
    ratings_str = input("👉 Allowed ratings (e.g. PG, PG-13, R - comma-separated, or Enter for all): ").strip()
    allowed_ratings = [r.strip().upper() for r in ratings_str.split(",") if r.strip()]

    # Preferred moods
    moods_str = input("👉 Desired moods/vibes (e.g. dark, mind-bending, witty - comma-separated): ").strip()
    preferred_moods = [m.strip() for m in moods_str.split(",") if m.strip()]

    print_divider()
    print("Preferences recorded. Starting agent recommendation loop...")
    print_divider()

    # 2. Agent Action & Feedback Learning Loop
    recommendation_round = 1

    while True:
        # Ask the agent for the best candidate
        suggestions = agent.recommend(
            max_runtime=max_runtime,
            disliked_genres=disliked_genres,
            allowed_ratings=allowed_ratings,
            preferred_moods=preferred_moods,
            top_n=1
        )

        if not suggestions:
            print("\n❌ No more movies match your constraints and preference profile!")
            break

        movie = suggestions[0]
        score = agent.engine.calculate_score(movie, preferred_moods, agent.learned_weights)

        print(f"\n🎯 [Recommendation #{recommendation_round}]")
        print(f"   Title:         {movie['title']} ({movie['release_year']})")
        print(f"   Genre:         {movie['genre']}")
        print(f"   Director:      {movie['director']}")
        print(f"   Runtime:       {movie['runtime_min']} mins")
        print(f"   Content Rating:{movie['content_rating']}")
        print(f"   Mood Tags:     {', '.join(movie['mood_tags'])}")
        print(f"   Agent Score:   {score}")

        # Feedback collection
        while True:
            feedback = input("\nDo you like this suggestion? ([y]es / [n]o / [q]uit): ").strip().lower()
            if feedback in ["y", "yes", "n", "no", "q", "quit"]:
                break
            print("Please enter 'y' for thumbs-up, 'n' for thumbs-down, or 'q' to exit.")

        if feedback in ["q", "quit"]:
            print("\nExiting session...")
            break

        liked = feedback in ["y", "yes"]
        agent.register_feedback(movie, liked=liked)

        status_msg = "👍 Feedback Recorded: Positive (+0.4 to attributes)" if liked else "👎 Feedback Recorded: Negative (-0.4 to attributes)"
        print(status_msg)
        
        display_agent_memory(agent)
        print_divider()
        recommendation_round += 1

    print("\nFinal Agent State Summary:")
    display_agent_memory(agent)
    print("\nSession ended. Thank you for using the agent!")

if __name__ == "__main__":
    run_recommender()