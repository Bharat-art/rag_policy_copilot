import requests
import os
import numpy as np
import pandas as pd
import faiss


from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

Document_folder = "documents"

EMbedding_model = SentenceTransformer('all-MiniLM-L6-v2')

OLLAMA_MODEL = "mistral:latest"

chunk_size = 100
chunk_overlap = 20

TOP_K = 3

def load_documents(folder):

    documents = []

    for filename in os.listdir(folder):

        filepath = os.path.join(folder, filename)

        if filename.endswith(".txt"):

            with open(filepath, "r", encoding="utf-8") as file:
                text = file.read()

            documents.append({
                "source": filename,
                "page": None,
                "text": text
            })

        elif filename.endswith(".pdf"):

            reader = PdfReader(filepath)

            for page_number, page in enumerate(reader.pages):

                text = page.extract_text() or ""

                if text.strip():
                    documents.append({
                        "source": filename,
                        "page": page_number + 1,
                        "text": text
                    })

    return documents


def create_chunks(documents, chunk_size=100, overlap=20):
    chunks = []

    for doc in documents:
        words = doc["text"].split()

        start = 0

        while start < len(words):
            end = start + chunk_size

            chunk_text = " ".join(words[start:end])

            chunks.append({
                "text": chunk_text,
                "source": doc["source"],
                "page": doc.get("page", 1)
            })

            start += chunk_size - overlap

    return chunks


def generate_embeddings(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = EMbedding_model.encode(
        texts,
        normalize_embeddings=True
    )

    print("Embedding shape:", embeddings.shape)

    return embeddings


def create_vector_index(embeddings):

    # Get embedding dimensions
    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Convert embeddings to float32
    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    # Add embeddings to FAISS
    index.add(embeddings)

    print("FAISS index created!")
    print("Total vectors:", index.ntotal)
    print("Vector dimensions:", index.d)

    return index

def retrieve(question, index, chunks, top_k=3):

    # Convert user question into an embedding
    query_embedding = EMbedding_model.encode(
        [question],
        normalize_embeddings=True
    )

    # Convert to float32
    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )

    # Search FAISS
    scores, indices = index.search(
        query_embedding,
        top_k
    )

    # Retrieve original text
    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append({
                "score": float(score),
                "text": chunks[idx]["text"],
                "source": chunks[idx]["source"]
            })

    return results


def generate_answer(question, retrieved_chunks):

    # Combine retrieved document chunks into context
    context = ""

    for i, chunk in enumerate(retrieved_chunks):
        context += f"""
        Document {i + 1}
        Source: {chunk['source']}
        Content: {chunk['text']}
        """

    # Create prompt for LLM
    prompt = f"""
    You are a helpful technical assistant.

    Answer the user's question using only the
    information provided in the context.

    If the answer is not available in the context,
    clearly say that you don't have enough information.

    Context:
    {context}

    User Question:
    {question}

    Answer:
    """

    # Send prompt to Ollama
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["response"]


output_folder = load_documents(Document_folder)
output_chunks = create_chunks(output_folder, chunk_size, chunk_overlap)
# print(f"Loaded {len(output_folder)} documents from {Document_folder}")
# print(f"Created {len(output_chunks)} chunks")
embeddings = generate_embeddings(output_chunks)
# print(f"Generated embeddings with shape: {embeddings.shape}")
# print(embeddings)
# print(output_chunks)
# print(EMbedding_model.device)

output_vectors = create_vector_index(embeddings)

check_results = retrieve("What is the purpose of this document?", output_vectors, output_chunks, TOP_K)

output_data = check_results
# print(output_data)
# print(f"Retrieved {len(output_data)} results:")

get_answer = generate_answer("What is the purpose of this document?", output_data)
print(get_answer)


