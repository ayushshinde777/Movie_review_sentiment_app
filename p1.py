import pandas as pd
from nltk import word_tokenize
from nltk.corpus import stopwords
from string import punctuation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from pickle import dump

data = pd.read_csv("movie_reviews_dataset.csv")

def clean_review(txt):
    txt = txt.lower()
    txt = word_tokenize(txt)
    txt = [t for t in txt if t not in punctuation]
    txt = [t for t in txt if t not in stopwords.words("english")]
    txt = " ".join(txt)
    return txt

data["clean_review"] = data["review"].apply(clean_review)

cv = CountVectorizer()
vector = cv.fit_transform(data["clean_review"])

features = pd.DataFrame(vector.toarray(), columns=cv.get_feature_names_out())
features["stars"] = data["stars"]
genre_dummies = pd.get_dummies(data["genre"], prefix="genre")
features = pd.concat([features, genre_dummies], axis=1)

target = data["label"]

model = MultinomialNB()
model.fit(features.values, target)

with open("review_cv.pkl", "wb") as f:
    dump(cv, f)

with open("review_model.pkl", "wb") as f:
    dump(model, f)
