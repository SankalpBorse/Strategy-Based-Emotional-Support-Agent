import re
import spacy

# Load spaCy model once
try:
    nlp = spacy.load("en_core_web_sm")
except:
    nlp = None  # fallback if not installed


# -----------------------------
# REGEX PATTERNS
# -----------------------------
PHONE_PATTERN = r'\b\d{8,12}\b'
EMAIL_PATTERN = r'\S+@\S+'
URL_PATTERN = r'(https?://\S+|www\.\S+)'

# Optional (India-specific patterns)
AADHAAR_PATTERN = r'\b\d{4}\s?\d{4}\s?\d{4}\b'


# -----------------------------
# MAIN FILTER FUNCTION
# -----------------------------
def apply_privacy_filter(text: str):
    """
    Returns:
        sanitized_text (str)
        pii_detected (bool)
    """

    pii_detected = False
    sanitized_text = text

    # --- Regex-based masking ---
    if re.search(PHONE_PATTERN, sanitized_text):
        sanitized_text = re.sub(PHONE_PATTERN, "[PHONE]", sanitized_text)
        pii_detected = True

    if re.search(EMAIL_PATTERN, sanitized_text):
        sanitized_text = re.sub(EMAIL_PATTERN, "[EMAIL]", sanitized_text)
        pii_detected = True

    if re.search(URL_PATTERN, sanitized_text):
        sanitized_text = re.sub(URL_PATTERN, "[URL]", sanitized_text)
        pii_detected = True

    if re.search(AADHAAR_PATTERN, sanitized_text):
        sanitized_text = re.sub(AADHAAR_PATTERN, "[AADHAAR]", sanitized_text)
        pii_detected = True

    # Simple rule-based name detection
    if "my name is" in sanitized_text.lower():
        name_part = sanitized_text.lower().split("my name is")[-1].strip().split(" ")[0]
        sanitized_text = sanitized_text.replace(name_part, "[PERSON]")
        pii_detected = True

    COMMON_LOCATIONS = ["nashik", "mumbai", "pune", "delhi", "bangalore"]

    for loc in COMMON_LOCATIONS:
        if loc in sanitized_text.lower():
            sanitized_text = re.sub(loc, "[GPE]", sanitized_text, flags=re.IGNORECASE)
            pii_detected = True

    # --- Named Entity Recognition (if spaCy available) ---
    if nlp:
        doc = nlp(sanitized_text.title())
        for ent in doc.ents:
            if ent.label_ in ["PERSON", "GPE", "ORG", "LOC"]:
                sanitized_text = sanitized_text.replace(ent.text, f"[{ent.label_}]")
                pii_detected = True

    return sanitized_text, pii_detected