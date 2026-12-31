"""A configurable synthetic population and sequential cascade generator.

No API calls, real social posts, or real account data are used.
Parameters are illustrative assumptions, not empirically calibrated estimates.
"""
import numpy as np

CLASSES = ("negative", "neutral", "positive")
EDGES = ("RETWEETS", "QUOTES", "REPLIES")
FEATURES = ("description_present", "followers_count", "following_count",
            "geo_enabled", "language_present", "location_present",
            "average_posts_per_day", "account_age_days")


def validate_config(c):
    if not (1 <= c["n_cascades"] <= c["n_posts"]):
        raise ValueError("n_cascades must be between 1 and n_posts")
    if c["n_accounts"] < 2 or c["model_training_accounts"] < 100:
        raise ValueError("Need at least two network accounts and 100 training accounts")
    if not 0 < c["bot_prevalence"] < 1:
        raise ValueError("bot_prevalence must be strictly between zero and one")
    for p in ([c["interaction_probabilities"][e] for e in EDGES],
              c["sentiment_probabilities"]):
        if len(p) != 3 or min(p) < 0 or not np.isclose(sum(p), 1):
            raise ValueError("Each probability vector must have three values summing to one")
    if not 0 <= c["sentiment_correct_probability"] <= 1:
        raise ValueError("Invalid sentiment correctness probability")
    if c["recency_scale_posts"] <= 0 or c["attachment_exponent"] < 0:
        raise ValueError("Invalid attachment parameters")
    if not (0 < c["pagerank_damping"] < 1 and c["pagerank_tolerance"] > 0
            and c["pagerank_max_iterations"] > 0):
        raise ValueError("Invalid PageRank parameters")


def population(n, rng, c, prefix):
    """Sample latent account types and eight overlapping metadata features."""
    is_bot = rng.random(n) < c["bot_prevalence"]
    rows = []
    for i, bot in enumerate(is_bot):
        # Overlapping distributions deliberately avoid a perfectly separable toy problem.
        age = int(np.clip(rng.lognormal(6.6 - .55 * bot, 0.95), 1, 9500))
        avg = float(np.clip(rng.lognormal(0.65 + .85 * bot, 1.05), .02, 150))
        row = dict(account_id=f"{prefix}{i:06d}", true_bot=int(bot),
                   description_present=int(rng.random() < (.58 if bot else .80)),
                   followers_count=int(rng.lognormal(4.7 - .35 * bot, 1.55)),
                   following_count=int(rng.lognormal(4.4 + .45 * bot, 1.4)),
                   geo_enabled=int(rng.random() < (.08 if bot else .22)),
                   language_present=int(rng.random() < (.91 if bot else .97)),
                   location_present=int(rng.random() < (.35 if bot else .68)),
                   average_posts_per_day=round(avg, 4), account_age_days=age)
        row["tweet_count"] = max(1, round(age * avg))
        row["user_created_at"] = str(c["year"] - age // 365)
        rows.append(row)
    return rows


def generate(c, rng, accounts):
    """Sample posts and one observed parent per non-seed post.

    Edges point from the referencing post to its referenced parent.
    A root per cascade gives a directed forest by construction.
    """
    nodes, edges, truth = [], [], []
    n = c["n_posts"]
    aweights = np.array([a["average_posts_per_day"]**.35 for a in accounts])
    total = aweights.sum()
    if total > 0:
        aweights /= total
    else:
        aweights = np.full(len(accounts),1/len(accounts))
    child_counts = np.zeros(n, dtype=int)
    cascade_ids = np.arange(n) % c["n_cascades"]
    history = [[] for _ in range(c["n_cascades"])]
    elapsed = 0.0
    languages = ("en", "es", "fr", "de", "other")
    countries = ("", "GB", "US", "FR", "DE", "ES", "GR", "ZA")
    for i, cascade in enumerate(cascade_ids):
        a = accounts[int(rng.choice(len(accounts), p=aweights))]
        post_id = f"p{i:06d}"
        prior = history[cascade]
        depth = 0
        if prior:
            candidates = np.asarray(prior)
            weights = ((1 + child_counts[candidates]) ** c["attachment_exponent"]
                       * np.exp(-(i - candidates) / c["recency_scale_posts"]))
            parent = int(rng.choice(candidates, p=weights / weights.sum()))
            label = str(rng.choice(EDGES, p=[c["interaction_probabilities"][e] for e in EDGES]))
            depth = nodes[parent]["properties"]["depth"] + 1
            child_counts[parent] += 1
            edges.append({"id": f"e{len(edges):06d}", "label": label,
                          "start_id": post_id, "end_id": nodes[parent]["id"]})
        # Increasing relative times; this is a simulation clock, not a calendar observation.
        elapsed += float(rng.exponential(10)) if i else 0
        sentiment = int(rng.choice(3, p=c["sentiment_probabilities"]))
        # Set graph-dependent counts after construction.
        props = {"influenceScore": None, "like_count": 0,
                 "user_created_at": a["user_created_at"], "botClassify": None,
                 "reply_count": 0, "retweet_count": 0, "impression_count": 0,
                 "tweet_count": a["tweet_count"], "tweet_created_at": str(c["year"]),
                 "depth": depth, "edit_history_count": 1 + int(rng.random() < .04),
                 "lang": str(rng.choice(languages, p=[.88,.04,.03,.03,.02])),
                 "quote_count": 0,
                 "country": str(rng.choice(countries, p=[.55,.10,.12,.06,.05,.05,.04,.03])),
                 "prediction_class": None, "prediction_label": None,
                 "prediction_probability": None}
        nodes.append({"id": post_id, "labels": ["Tweet"], "properties": props})
        truth.append({"post_id": post_id, "account_id": a["account_id"],
                      "cascade_id": f"c{cascade:04d}", "elapsed_minutes": round(elapsed, 6),
                      "true_sentiment_class": sentiment, "true_sentiment_label": CLASSES[sentiment]})
        prior.append(i)
    byid = {node["id"]: node["properties"] for node in nodes}
    counts = dict(RETWEETS="retweet_count", QUOTES="quote_count", REPLIES="reply_count")
    for e in edges:
        byid[e["end_id"]][counts[e["label"]]] += 1
    for i, node in enumerate(nodes):
        p = node["properties"]
        # The three relationship counts refer exactly to captured edges, not platform totals.
        popularity = float(rng.lognormal(1.7 + .28*np.log1p(child_counts[i]), 1.2))
        likes = int(rng.poisson(popularity))
        p["like_count"] = likes
        p["impression_count"] = likes + int(child_counts[i]) + int(rng.poisson(25*popularity))
    return nodes, edges, truth
