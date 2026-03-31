import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict


class EmotionPredictor:
    """
    Fast, frozen GoEmotions multi-label emotion predictor.
    Model: roberta-base fine-tuned on GoEmotions.
    """

    def __init__(
        self,
        model_name: str = "SamLowe/roberta-base-go_emotions",
        max_length: int = 256,
        threshold: float = 0.3,
        device: str = None
    ):
        """
        Args:
            model_name: HuggingFace model name
            max_length: max tokens (padding + truncation applied)
            threshold: probability threshold for multi-label selection
            device: "cuda" / "cpu" (auto if None)
        """

        self.max_length = max_length
        self.threshold = threshold

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load tokenizer & model (ONCE)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

        # Label mapping
        self.id2label = self.model.config.id2label

    # -------------------------------------------------
    # MAIN PREDICTION METHOD
    # -------------------------------------------------
    @torch.no_grad()
    def predict(self, text: str) -> Dict:
        """
        Predict emotions for a single text.

        Returns:
            {
              "top_emotion": str,
              "active_emotions": List[str],
              "scores": Dict[label, probability]
            }
        """

        inputs = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.model(**inputs).logits

        # GoEmotions is multi-label → sigmoid
        probs = torch.sigmoid(logits)[0]

        scores = {
            self.id2label[i]: float(probs[i])
            for i in range(len(probs))
        }

        # Active emotions (above threshold)
        active_emotions = [
            label for label, score in scores.items()
            if score >= self.threshold
        ]

        # Top emotion (highest probability)
        top_emotion = max(scores, key=scores.get)

        return {
            "top_emotion": top_emotion,
            "active_emotions": active_emotions,
            "scores": scores
        }
