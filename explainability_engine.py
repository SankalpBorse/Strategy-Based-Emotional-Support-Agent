import torch
from captum.attr import Saliency


class ExplainabilityEngine:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.saliency = Saliency(self.forward_func)

    def forward_func(self, inputs_embeds, attention_mask):
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask
        )
        return outputs.logits

    def explain(self, text, target_label_idx):
        # -------------------------
        # Tokenize (short length for speed)
        # -------------------------
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=256
        )

        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        # -------------------------
        # Get embeddings
        # -------------------------
        embeddings = self.model.distilbert.embeddings(input_ids)
        embeddings.requires_grad_()  # IMPORTANT

        # -------------------------
        # Compute saliency (FAST)
        # -------------------------
        attributions = self.saliency.attribute(
            inputs=embeddings,
            additional_forward_args=(attention_mask,),
            target=target_label_idx
        )

        # -------------------------
        # Token mapping
        # -------------------------
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])

        scores = attributions.sum(dim=-1).squeeze().detach().cpu().numpy()

        # Normalize
        scores = scores / (abs(scores).max() + 1e-8)

    
        filtered = [(t, s) for t, s in zip(tokens, scores) if t not in ["[PAD]", "[CLS]", "[SEP]"]]
        return filtered