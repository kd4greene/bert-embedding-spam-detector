# BERT Embeddings for Spam Detection & Similar-Message Search

This revisits the [from-scratch naive Bayes filter](https://github.com/kd4greene/naive-bayes-spam-from-scratch) with **pretrained transformer embeddings** instead of hand-built features, using the same Enron corpus.

📓 [Notebook](bert_embedding_spam_detector.ipynb)

## Approach
1. **Embed** every email (subject + body) as a **768-d BERT vector** (Hugging Face Transformers, PyTorch), running on GPU when available
2. **Linear spam model:** ordinary least squares on the embeddings alone, reaching a **training R² of 0.857**
3. **Semantic search:** encoded 10 free-text queries and retrieved the closest email in embedding space (L2 distance)

**Why it matters:** the same embeddings support both classification and search. That one-representation, many-tasks pattern underpins modern NLP systems.

**Skills:** transformer embeddings · transfer learning · vector search · Hugging Face

<sub>Built for AI in the Field (DX704), M.S. in Data Science and Artificial Intelligence, Boston University, Fall 2026. Problem setup, simulators, and datasets provided by the course.</sub>
