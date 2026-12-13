from ml_model_audit.rag import DOCUMENTS, FakeModel, Retriever, answer


def test_retrieves_most_relevant_document():
    r = Retriever(DOCUMENTS)
    top = r.top_k("probability of a binary outcome", k=1)
    assert "logistic" in top[0].lower()


def test_prompt_contains_retrieved_context_and_model_is_called_once():
    r = Retriever(DOCUMENTS)
    model = FakeModel()
    out = answer("which method groups points by density", r, model, k=1)
    assert out == "fake answer"
    assert len(model.prompts) == 1
    assert "DBSCAN" in model.prompts[0]
