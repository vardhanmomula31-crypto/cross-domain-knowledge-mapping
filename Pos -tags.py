import nltk
from nltk.tokenize import word_tokenize

# Download required resources
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger_eng') # Download the specific English tagger

# Sentence
text = "The students are studying NLP in the lab."

# Tokenize the sentence into words
words = word_tokenize(text)

# Perform POS tagging
pos_tags = nltk.pos_tag(words)

# Display the result
print(pos_tags)