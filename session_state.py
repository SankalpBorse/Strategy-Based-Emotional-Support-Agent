from collections import deque
from typing import Tuple


EMOTION_SCORE = {
        # Positive
        "admiration": 0,
        "amusement": 0,
        "approval": 0,
        "gratitude": 0,
        "joy": 0,
        "love": 0,
        "optimism": 0,
        "pride": 0,
        "relief": 0,

        # Neutral / cognitive
        "neutral": 1,
        "curiosity": 1,
        "realization": 1,
        "confusion": 1,

        # Mild negative
        "disappointment": 3,
        "disapproval": 3,
        "sadness": 3,
        "remorse": 3,
        "grief": 3,
        "embarrassment": 3,

        # Strong negative
        "anger": 4,
        "annoyance": 4,
        "fear": 4,
        "disgust": 4,
        "nervousness": 4,

        # Mixed / desire-related
        "desire": 1,
        "excitement": 0,
        "surprise": 1,
        "caring": 0
    }

class SessionStateTracker:
    """
    Tracks emotional progression across turns
    and determines session state.
    """

    def __init__(
        self,
        k: int = 3,
        threshold: float = 0.2,
        max_history: int = 15
    ):
        """
        Args:
            k: window size for delta calculation
            threshold: decision threshold for session state
            max_history: maximum stored emotion history
        """

        self.k = k
        self.threshold = threshold
        self.max_history = max_history

        self.emotion_history = deque(maxlen=max_history)

        self.emotion_score = EMOTION_SCORE

    def update(self, emotion: str) -> Tuple[float, str]:
        """
        Update emotion history and compute session state.

        Args:
            emotion: current emotion label (string)

        Returns:
            delta (float), session_state (str)
        """

        score = self.emotion_score.get(emotion, 1)
        self.emotion_history.append(score)

        delta = self._compute_delta()
        state = self._get_state(delta)

        return delta, state

    def _compute_delta(self) -> float:
        if len(self.emotion_history) < self.k + 1:
            return 0.0

        recent = list(self.emotion_history)[-self.k:]
        previous = list(self.emotion_history)[-(self.k + 1):-1]

        recent_avg = sum(recent) / len(recent)
        prev_avg = sum(previous) / len(previous)

        return recent_avg - prev_avg

    def _get_state(self, delta: float) -> str:
        if delta < -self.threshold:
            return "improving"
        elif delta > self.threshold:
            return "worsening"
        else:
            return "stagnating"
