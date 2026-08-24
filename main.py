import os
from dotenv import load_dotenv
from google import genai
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY")) 


CORPUS_DIR=Path("corpus")
def load_documents():
    documents=[]
    for file_path in CORPUS_DIR.glob("*.md"):
        text=file_path.read_text(encoding="utf-8")
        documents.append({
            "doc_name":file_path.name,
            "text":text,
        })
    return documents    

def chunk_text(text,chunk_size=700,overlap=100):
    chunks =[]
    start=0
    while start<len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start+=chunk_size - overlap
    return chunks


def create_chunks(documents):
    chunks=[]
    for document in documents:
        text_chunks=chunk_text(document["text"])
        for chunk in text_chunks:
            chunks.append({
                "text":chunk,
                "doc_name":document['doc_name'],
            })
    return chunks

class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
        )
        texts = [chunk["text"] for chunk in chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, question, top_k=5):
        question_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(
            question_vector,
            self.matrix
        )[0]
        
        ranked_indices = scores.argsort()[::-1][:top_k]
        results = []
        for index in ranked_indices:
            results.append({
                "text": self.chunks[index]["text"],
                "doc_name": self.chunks[index]["doc_name"],
                "score": float(scores[index])
            })
        return results


def generate_answer(question, retrieved_chunks):
    context_parts = []
    for chunk in retrieved_chunks:
        context_parts.append(f"source: {chunk['doc_name']}\n{chunk['text']}")
    context = "\n---\n".join(context_parts)

    prompt = f"""You are an internal assistant at Meridian. Answer the question based ONLY on the provided handbook context.
If the context does not contain the answer, you must respond with EXACTLY "The handbook does not cover this." or "I don't know." Do not assume or extrapolate.

Question: {question}

Handbook context:
{context}"""

    # Try different model versions in case one is deprecated/unavailable
    for model_name in ["gemini-3.6-flash", "gemini-2.0-flash", "gemini-2.5-flash"]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text.strip()
        except Exception:
            continue
            
    # Final fallback attempt
    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt,
    )
    return response.text.strip()


def answer(question: str) -> dict:
    retrieved_chunks = retriever.retrieve(question, top_k=5)
    answer_text = generate_answer(question, retrieved_chunks)
    
    lower_ans = answer_text.lower()
    if "does not cover this" in lower_ans or "don't know" in lower_ans or "do not know" in lower_ans:
        return {
            "answer": "The handbook does not cover this.",
            "citations": [],
            "supported": False
        }
        
    citations = []
    for chunk in retrieved_chunks:
        doc_name = chunk["doc_name"]
        citation_name = doc_name[:-3] if doc_name.endswith(".md") else doc_name
        if citation_name not in citations:
            citations.append(citation_name)
            
    return {
        "answer": answer_text,
        "citations": citations,
        "supported": True
    }

    
        


def print_retrieval_results(results):
    for i,result in enumerate(results,start=1):
        print(f"\n"+"="*60)
        print(f"Result {i}")
        print(f"Document:{result['doc_name']}")
        print(f"Score:{result['score']:.4f}")
        print(f"Text:{result['text']}") 
# Initialize RAG resources globally so that they are loaded when main.py is imported
documents = load_documents()
chunks = create_chunks(documents)
retriever = Retriever(chunks)

if __name__=="__main__":
    print(f"document loaded:{len(documents)}")
    print(f"chunks created:{len(chunks)}")
    print("retriever ready")

    question=input("Ask your question: ")
    print("\nQuestion")

    result=answer(question)
    print("question:",question)
    print("answer:",result['answer'])
    print("supported:",result['supported'])
    print("citations:",result['citations'])
    