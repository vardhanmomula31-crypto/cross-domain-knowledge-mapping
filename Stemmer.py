from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt')

# create stemmer
Stemmer = PorterStemmer()

# sample text
text = "He was studies and beautifully explained it easily"

# tokenize text
tokens = word_tokenize(text)

# Apply stemming
stemmed_words = [Stemmer.stem(word) for word in tokens]

print("Original words:", tokens)
print("After Stemming:", stemmed_words)