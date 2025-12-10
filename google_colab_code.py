import nltk
nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize
#sample text
text = "Data sicence fun"
#tokenize text
tokens = word_tokenize(text)
print("Tokens:", tokens)



