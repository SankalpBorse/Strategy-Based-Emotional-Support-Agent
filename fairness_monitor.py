import numpy as np
from collections import defaultdict


class FairnessMonitor:
    """
    Tracks fairness across emotional groups.
    """

    def __init__(self):
        self.records = []

    def update(self, emotion: str, strategy: str, probs: dict):
        """
        Store prediction record
        """
        self.records.append({
            "emotion": emotion,
            "strategy": strategy,
            "probs": probs
        })

    # ----------------------------------------
    # 1. Strategy Distribution per Emotion
    # ----------------------------------------
    def compute_distribution(self):
        dist = defaultdict(lambda: defaultdict(int))

        for r in self.records:
            dist[r["emotion"]][r["strategy"]] += 1

        return dist

    # ----------------------------------------
    # 2. Confidence Bias Check
    # ----------------------------------------
    def confidence_by_emotion(self):
        conf = defaultdict(list)

        for r in self.records:
            conf[r["emotion"]].append(max(r["probs"].values()))

        return {
            e: np.mean(v) for e, v in conf.items() if v
        }

    # ----------------------------------------
    # 3. KL Divergence (Bias Metric)
    # ----------------------------------------
    def compute_bias_score(self):
        dist = self.compute_distribution()

        all_strategies = set()
        for d in dist.values():
            all_strategies.update(d.keys())

        # global distribution
        global_dist = defaultdict(int)
        for d in dist.values():
            for k, v in d.items():
                global_dist[k] += v

        total_global = sum(global_dist.values())
        global_probs = {
            k: v / total_global for k, v in global_dist.items()
        }

        bias_scores = {}

        for emotion, d in dist.items():
            total = sum(d.values())
            emotion_probs = {
                k: d.get(k, 0) / total for k in all_strategies
            }

            kl = 0
            for k in all_strategies:
                p = emotion_probs[k]
                q = global_probs.get(k, 1e-8)
                if p > 0:
                    kl += p * np.log(p / q)

            bias_scores[emotion] = kl

        return bias_scores