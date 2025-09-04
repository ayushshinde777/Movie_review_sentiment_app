from flask import Flask, request, render_template
from nltk import word_tokenize
from nltk.corpus import stopwords
from string import punctuation
from pickle import load
import numpy as np

# ---- Text cleaning function ----
def clean_review(txt):
    txt = txt.lower()
    txt = word_tokenize(txt)
    txt = [t for t in txt if t not in punctuation]
    txt = [t for t in txt if t not in stopwords.words("english")]
    txt = " ".join(txt)
    return txt

# ---- Load vectorizer and model ----
with open("review_cv.pkl", "rb") as f:
    cv = load(f)

with open("review_model.pkl", "rb") as f:
    model = load(f)

# ---- Flask app ----
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        # --- Get inputs from form ---
        review_text = request.form.get("re", "")
        genre = request.form.get("genre", "Unknown")     # dropdown/textbox
        rating = request.form.get("rating", "3")         # default = 3 stars
       
        # --- Clean and vectorize review ---
        cleaned = clean_review(review_text)
        text_features = cv.transform([cleaned]).toarray()

        # --- Handle genre (simple one-hot encoding) ---
        genres_list = ["Action","Drama","Comedy","Romance","Horror","Thriller"]
        genre_vector = [1 if genre == g else 0 for g in genres_list]

        # --- Handle star rating safely ---
        try:
            rating_value = int(rating)
        except:
            rating_value = 3   # default if invalid

      
        # --- Combine all features ---
        extra_features = np.array([[rating_value] + genre_vector])
        final_features = np.hstack([text_features, extra_features])

        # --- Prediction ---
        prediction = model.predict(final_features)

        if prediction[0] == "p":
            msg = f"We are delighted that you liked the movie! (⭐ {rating_value})"
        else:
            msg = f"Sorry to know you did not like it. (⭐ {rating_value})"

        return render_template("home.html", msg=msg)

    return render_template("home.html")

if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)
