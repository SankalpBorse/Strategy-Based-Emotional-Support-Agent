import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from typing import Dict


class StrategyPredictor:
    """
    Fast inference wrapper for trained DistilBERT strategy classifier.
    """

    def __init__(
        self,
        model_dir: str,
        max_length: int = 256,
        device: str = None
    ):
        """
        Args:
            model_dir: path to trained model folder
            max_length: max token length (padding + truncation)
            device: "cuda" or "cpu" (auto if None)
        """

        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load tokenizer & model (ONCE)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        self.tokenizer.truncation_side = "left"
        self.model = DistilBertForSequenceClassification.from_pretrained(model_dir)

        self.model.to(self.device)
        self.model.eval()

        # Label mapping from config.json
        self.id2label = self.model.config.id2label

    # --------------------------------------------------
    # MAIN PREDICTION METHOD
    # --------------------------------------------------
    @torch.no_grad()
    def predict(self, context: str) -> Dict:
        """
        Predict strategy for a given dialogue context.

        Returns:
            {
              "strategy": str,
              "confidence": float,
              "probs": {label: prob}
            }
        """

        inputs = self.tokenizer(
            context,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        logits = self.model(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0]

        pred_id = torch.argmax(probs).item()
        pred_label = self.id2label[pred_id]
        confidence = float(probs[pred_id])

        prob_map = {
            self.id2label[i]: float(probs[i])
            for i in range(len(probs))
        }

        return {
            "strategy": pred_label,
            "confidence": confidence,
            "probs": prob_map
        }
