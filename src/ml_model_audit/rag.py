from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DOCUMENTS = [
    "Linear regression fits a straight line by least squares.",
    "Logistic regression models the probability of a binary outcome with a sigmoid.",
    "K-means assigns points to the nearest of k centers and updates the centers.",
    "DBSCAN groups points by density and labels sparse points as noise.",
    "SHAP attributes a model's prediction to each feature additively.",
]


class TextModel(Protocol):
    def generate(self, prompt: str) -> str: ...


class Retriever:
    def __init__(self, documents):
        self.documents = list(documents)
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(self.documents)

    def top_k(self, query, k=2):
        q = self.vectorizer.transform([query])
        sims = (self.matrix @ q.T).toarray().ravel()
        order = np.argsort(sims)[::-1][:k]
        return [self.documents[i] for i in order]


class FakeModel:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return "fake answer"


def answer(query, retriever, model, k=2):
    context = retriever.top_k(query, k)
    prompt = "Context:\n" + "\n".join(context) + f"\n\nQuestion: {query}\nAnswer:"
    return model.generate(prompt)
