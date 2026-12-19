import pandas as pd
import re
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Upload CSV
from google.colab import files
uploaded = files.upload()
csv_filename = next(iter(uploaded))

# Read CSV
df = pd.read_csv(csv_filename)
df.columns = df.columns.str.strip()

if not {"Question", "Answer"}.issubset(df.columns):
    raise ValueError("CSV needs Question and Answer columns")

df = df.dropna(subset=["Question", "Answer"]).reset_index(drop=True)

# Preprocessing
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()

questions = df["Question"].apply(preprocess).tolist()

# ML Model
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True
)

question_vectors = vectorizer.fit_transform(questions)

# Question Answering
UNKNOWN = "Sorry, information not available in CSV."
THRESHOLD = 0.45

def ask_question(user_question):
    if not str(user_question).strip():
        return UNKNOWN

    clean = preprocess(user_question)
    user_vector = vectorizer.transform([clean])

    if user_vector.nnz == 0:
        return UNKNOWN

    scores = cosine_similarity(
        user_vector, question_vectors
    )[0]

    best_index = scores.argmax()
    best_score = scores[best_index]

    if best_score < THRESHOLD:
        return UNKNOWN

    return str(df.iloc[best_index]["Answer"])

# Test
print(ask_question("What is my name?"))
print(ask_question("Who is the President of America?"))

# Save model
joblib.dump({
    "vectorizer": vectorizer,
    "question_vectors": question_vectors,
    "data": df,
    "threshold": THRESHOLD
}, "balaji_csv_ai_model.pkl")

print("Model created successfully!")
