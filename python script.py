import spacy
from typing import List, Dict

# --- Setup ---
# Load the small English SpaCy model.
# Ensure you have installed it: 'python -m spacy download en_core_web_sm'
try:
    nlp = spacy.load("en_core_web_sm")
    print("SpaCy model loaded successfully.")
except OSError:
    print("Error: SpaCy model 'en_core_web_sm' not found.")
    print("Please run: python -m spacy download en_core_web_sm")
    exit()

# --- Hypothetical Dataset ---
# In a real scenario, this would be loaded from a file (e.g., CSV, database, or list of documents).
# We are using a list of strings as the "entire dataset."
DATASET = [
    "The new CEO of the company announced a major shift in strategy yesterday.",
    "Data analysis techniques can reveal hidden trends and complex patterns.",
    "Our team uses Python to handle all large datasets efficiently.",
    "Gemini is a large language model from Google."
]

def extract_simple_relations(text: str) -> List[Dict[str, str]]:
    """
    Processes a single text string and extracts simple Subject-Verb-Object (SVO) relations.

    This function relies on SpaCy's dependency parser tags:
    - nsubj (Nominal Subject) for the Subject
    - ROOT (Main Verb) for the Relation/Predicate
    - dobj (Direct Object) or pobj (Prepositional Object) for the Object
    """
    doc = nlp(text)
    relations = []

    for token in doc:
        # We are primarily interested in the main verb of the sentence (the ROOT)
        # to anchor our relation extraction.
        if token.dep_ == "ROOT":
            subject = ""
            obj = ""

            # 1. Find the Subject (nsubj)
            # The subject is typically a dependent of the verb/root.
            for child in token.children:
                if child.dep_ == "nsubj":
                    # Simple rule: subject is the word itself + any modifiers before it.
                    subject = ' '.join([c.text for c in child.lefts]) + ' ' + child.text
                    break

            # 2. Find the Object (dobj or pobj via prep)
            for child in token.children:
                if child.dep_ == "dobj":
                    # Direct Object found
                    obj = ' '.join([c.text for c in child.lefts]) + ' ' + child.text
                    break
                
                # Check for Prepositional Phrases (e.g., 'handle (with) efficiency')
                elif child.dep_ == "prep":
                    # Look for the object of the preposition (pobj)
                    pobj_children = [p for p in child.children if p.dep_ == "pobj"]
                    if pobj_children:
                        pobj = pobj_children[0]
                        obj = f"{child.text} {pobj.text}" # e.g., "in strategy"
                        # Simple rule for object + modifiers
                        obj = ' '.join([c.text for c in pobj.lefts]) + ' ' + obj
                        break
            
            # 3. Compile and store the relation triple
            if subject and obj:
                relations.append({
                    "subject": subject.strip(),
                    "predicate": token.lemma_, # Use the base form of the verb
                    "object": obj.strip(),
                    "source_sentence": token.sent.text.strip()
                })
                
    return relations

# --- Main Execution ---
def process_dataset_for_relations(dataset: List[str]):
    """Iterates over the entire dataset and extracts relations."""
    print("\n--- Starting Relation Extraction for Entire Dataset ---")
    
    all_extracted_relations = []
    
    # Iterate through each document in the dataset
    for i, document_text in enumerate(dataset):
        print(f"\nProcessing Document {i+1}...")
        
        # Extract relations from the current document
        relations = extract_simple_relations(document_text)
        all_extracted_relations.extend(relations)
        
        # Print results for the current document
        if relations:
            print(f"Source: \"{document_text}\"")
            for rel in relations:
                print(f"  -> Extracted Triple: ({rel['subject']}, {rel['predicate']}, {rel['object']})")
        else:
            print("  -> No simple relations extracted.")
            
    print("\n--- Summary of All Extracted Relations ---")
    print(f"Total relations extracted: {len(all_extracted_relations)}")
    # In a real application, you would save all_extracted_relations to a file (e.g., JSON or CSV)

if __name__ == "__main__":
    process_dataset_for_relations(DATASET)
