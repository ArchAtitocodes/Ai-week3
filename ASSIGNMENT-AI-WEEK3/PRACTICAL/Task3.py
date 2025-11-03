# ==========================================================
# Task 3: NLP with spaCy
# Dataset: Amazon Product Reviews (sample text)
# Goal:
# 1. Perform Named Entity Recognition (NER) to extract product names and brands.
# 2. Analyze sentiment (positive/negative) using a rule-based approach.
# ==========================================================

import spacy

# ----------------------------------------------------------
# Step 1: Load English NLP model
# ----------------------------------------------------------
# You may need to run once in terminal: python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

# ----------------------------------------------------------
# Step 2: Example Amazon product reviews
# ----------------------------------------------------------
reviews = [
    "I absolutely love my new Apple iPhone 14! The camera quality is fantastic.",
    "The Samsung Galaxy buds are terrible. Battery life barely lasts two hours.",
    "Amazon Echo is okay, but Alexa often misunderstands my commands.",
    "The Sony headphones are comfortable and have amazing sound clarity.",
    "I’m disappointed with the Lenovo laptop. It keeps overheating after a week."
]

# ----------------------------------------------------------
# Step 3: Define a simple rule-based sentiment analyzer
# ----------------------------------------------------------
positive_words = ["love", "fantastic", "great", "excellent", "amazing", "comfortable", "good"]
negative_words = ["terrible", "bad", "disappointed", "poor", "overheating", "worst"]

def get_sentiment(text):
    """Return sentiment label: Positive, Negative or Neutral."""
    text_lower = text.lower()
    pos = sum(word in text_lower for word in positive_words)
    neg = sum(word in text_lower for word in negative_words)
    if pos > neg:
        return "Positive"
    elif neg > pos:
        return "Negative"
    else:
        return "Neutral"

# ----------------------------------------------------------
# Step 4: Perform NER and sentiment analysis
# ----------------------------------------------------------
for review in reviews:
    doc = nlp(review)
    sentiment = get_sentiment(review)
    
    # Extract entities of type PRODUCT or ORG (common for brands/products)
    products = [ent.text for ent in doc.ents if ent.label_ in ("PRODUCT", "ORG")]
    
    print("="*60)
    print(f"Review: {review}")
    print(f"→ Extracted Entities: {products if products else 'None found'}")
    print(f"→ Sentiment: {sentiment}")
