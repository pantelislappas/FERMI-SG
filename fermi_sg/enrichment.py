"""Reproducible, independent analytical annotations.

The bot MLP is trained on independently simulated accounts. Sentiment predictions
are a noisy simulation of known latent sentiment, not NLP analysis of real text.
"""
import math
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .generator import FEATURES, CLASSES, population


def features(rows):
    x = np.array([[a[f] for f in FEATURES] for a in rows], dtype=float)
    for col in (1, 2, 6, 7):
        x[:, col] = np.log1p(x[:, col])
    return x


def bot_model(c, rng, accounts, nodes, truth, population_factory=population):
    train = population_factory(c["model_training_accounts"], rng, c, "train")
    y = np.array([a["true_bot"] for a in train])
    if len(set(y)) != 2:
        raise ValueError("Synthetic training sample must contain both account classes")
    x_train, x_test, y_train, y_test = train_test_split(
        features(train), y, test_size=.2, stratify=y, random_state=c["seed"])
    model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,64),
        activation="relu", solver="adam", max_iter=300, early_stopping=True,
        validation_fraction=.1, n_iter_no_change=15, random_state=c["seed"]))
    model.fit(x_train, y_train)
    # Model coding uses 1=bot; released compatibility field uses 0=bot, 1=human.
    pred = model.predict(x_test)
    botprob = model.predict_proba(features(accounts))[:, list(model.classes_).index(1)]
    byid = {a["account_id"]: a for a in accounts}
    for a, pr in zip(accounts, botprob):
        a["bot_probability"] = float(pr)
        a["predicted_bot"] = int(pr >= .5)
    for node, t in zip(nodes, truth):
        node["properties"]["botClassify"] = 1 - byid[t["account_id"]]["predicted_bot"]
    return {"scope": "independent synthetic holdout; not real-world FERMI model validation",
            "feature_order": list(FEATURES), "training_size": len(y_train),
            "holdout_size": len(y_test), "iterations": model[-1].n_iter_,
            "classification_report": classification_report(y_test,pred,labels=[0,1],
                target_names=["human","bot"],output_dict=True,zero_division=0),
            "confusion_matrix_order": ["human","bot"],
            "confusion_matrix": confusion_matrix(y_test,pred,labels=[0,1]).tolist()}


def sentiment(c, rng, nodes, truth):
    for node, t in zip(nodes, truth):
        actual = t["true_sentiment_class"]
        correct = rng.random() < c["sentiment_correct_probability"]
        pred = actual if correct else int(rng.choice([i for i in range(3) if i != actual]))
        # Arbitrary synthetic confidence, NOT a calibrated probability or RoBERTa output.
        conf = 1/3 + 2/3 * rng.beta(6 if correct else 2, 2 if correct else 4)
        node["properties"].update(prediction_class=pred, prediction_label=CLASSES[pred],
                                  prediction_probability=float(conf))


def influence(c, nodes, edges):
    """Directed standard PageRank then explicit likes adjustment and min-max scaling.

    This is not edge-weighted PageRank. The distinction is intentional.
    """
    n = len(nodes)
    ix = {node["id"]: i for i, node in enumerate(nodes)}
    src=np.array([ix[e["start_id"]] for e in edges], dtype=int)
    dst=np.array([ix[e["end_id"]] for e in edges], dtype=int)
    deg=np.bincount(src,minlength=n)
    rank=np.full(n,1/n)
    d=c["pagerank_damping"]
    for k in range(c["pagerank_max_iterations"]):
        incoming=np.bincount(dst,weights=rank[src]/deg[src],minlength=n)
        nxt=(1-d)/n + d*(incoming + rank[deg==0].sum()/n)
        error=float(np.abs(nxt-rank).sum()); rank=nxt
        if error < c["pagerank_tolerance"]:
            break
    else:
        raise RuntimeError("PageRank did not converge")
    adjusted=rank*np.array([1+math.log1p(x["properties"]["like_count"]) for x in nodes])
    span=float(adjusted.max()-adjusted.min())
    scaled=(adjusted-adjusted.min())/span if span else np.zeros(n)
    diagnostics=[]
    for node, raw, adj, val in zip(nodes,rank,adjusted,scaled):
        node["properties"]["influenceScore"]=float(val)
        diagnostics.append({"post_id":node["id"],"pagerank":float(raw),
            "likes_adjusted_score":float(adj),"influenceScore":float(val)})
    return diagnostics, {"iterations":k+1,"l1_delta":error,"pagerank_sum":float(rank.sum())}
