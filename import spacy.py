import spacy

# Load English language model
nlp = spacy.load("en_core_web_sm")

# Example sentence
text = "Elon Musk founded SpaceX in 2002."

# Process the text
doc = nlp(text)

print("Sentence:", text)
print("\nExtracted Triples:")

# Find subject, verb, and object
for token in doc:
    if token.dep_ == "ROOT":  # main verb
        subject = [w.text for w in token.lefts if w.dep_ in ("nsubj", "nsubjpass")]
        object_ = [w.text for w in token.rights if w.dep_ in ("dobj", "attr", "pobj")]
        if subject and object_:
            print(f"({subject[0]}, {token.lemma_}, {object_[0]})")