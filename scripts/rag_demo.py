"""
Demonstrate the RAG pipeline on the built-in document set with three sample questions.

Uses DOCUMENTS from rag.py: five one-line summaries of methods from this project. The
retriever ranks documents by TF-IDF cosine similarity to each question, and the script
prints the top document for each question. It then runs the full pipeline for one
question with FakeModel, which records the prompt and returns a fixed string, and prints
the answer and the exact prompt. No real language model is called.

Run from the repo root:
    PYTHONPATH=src python scripts/rag_demo.py

    Output from the run:
    question: How does logistic regression model a binary outcome?
    retrieved: ['Logistic regression models the probability of a binary outcome with a sigmoid.']
    question: Which method labels sparse points as noise?
    retrieved: ['DBSCAN groups points by density and labels sparse points as noise.']
    question: What does SHAP attribute to each feature?
    retrieved: ["SHAP attributes a model's prediction to each feature additively."]
    answer: fake answer
    prompt sent to model:
    Context:
    DBSCAN groups points by density and labels sparse points as noise.

    Question: Which method labels sparse points as noise?
    Answer:
"""

from ml_model_audit.rag import DOCUMENTS, FakeModel, Retriever, answer

retriever = Retriever(DOCUMENTS)

questions = [
    "How does logistic regression model a binary outcome?",
    "Which method labels sparse points as noise?",
    "What does SHAP attribute to each feature?",
]

for q in questions:
    print("question:", q)
    print("retrieved:", retriever.top_k(q, k=1))

model = FakeModel()
result = answer(questions[1], retriever, model, k=1)
print("answer:", result)
print("prompt sent to model:")
print(model.prompts[0])
