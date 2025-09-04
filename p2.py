import pandas as pd
from nltk import word_tokenize
from nltk.corpus import stopwords
from string import punctuation
from pickle import load

def clean_review(txt):
    txt = txt.lower()
    txt = word_tokenize(txt)
    txt = [t for t in txt if t not in punctuation]
    txt = [t for t in txt if t not in stopwords.words("english")]
    txt = " ".join(txt)
    return txt

with open("review_cv.pkl", "rb") as f:
    cv = load(f)

with open("review_model.pkl", "rb") as f:
    model = load(f)

re = input("Enter movie review: ")
stars = int(input("Enter stars (1–5): "))
genre = input("Enter genre (Action/Drama/Comedy/Romance/Horror/Thriller): ")

cre = clean_review(re)
vre = cv.transform([cre]).toarray()
vre_df = pd.DataFrame(vre, columns=cv.get_feature_names_out())

vre_df["stars"] = stars

all_genres = ["Action","Drama","Comedy","Romance","Horror","Thriller"]
for g in all_genres:
    vre_df[f"genre_{g}"] = 1 if genre == g else 0

ans = model.predict(vre_df.values)
print("Prediction:", ans[0])

res = model.predict_proba(vre_df.values)
print("Probabilities:", res)
