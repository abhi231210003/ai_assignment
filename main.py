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
    def __init__(self,chunks):
        self.chunks=chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
        )
        texts=[chunk["text"] for chunk in chunks]

        self.matrix = self.vectorizer.fit_transform(texts)
    

    def Retriever(self,question,top_k=5):
        question_vector=self.vectorizer.transform([question])
        scores=cosine_similarity(
            question_vector ,
            self.matrix
        )[0]
        
        ranked_indices=scores.argsort()[::-1][:top_k]
        results=[]
        for index in ranked_indices:
            results.append({
                "text":self.chunks[index]["text"],
                "doc_name":self.chunks[index]["doc_name"],
                "score":float(scores[index])
            })

        return results


def genereate_answer(question,retrieved_chunks):
    context_parts=[]
    for chunk in retrieved_chunks:
        context_parts.append(f"source:{chunk['doc_name']}\n"f"{chunk['text']}")
    context = "\n---\n".join(context_parts)

    prompt=f"""Question:{question}
    Handbook context:{context}"""
    response=client.models.generate_content(
        model="gemini-3.7-flash",
        contents=prompt,
        
    )
    return response.text.strip()

def answer(question:str)->dict:
    retrieved_chunks=retriever.retriever(question,top_k=5)
    answer_text = generate_answer(question,retrieved_chunks)
    if answer_text=="The handbook does not cover this.":
        return {
            "answer" :answer_text,
            "citations":[],
            "supported":False
        }
    citations=[]
    for chunk in retrieved_chunks:
        doc_name=chunk["doc_name"]
        if doc_name not in citaitons:
            citations.append(doc_name)
    return {
        "answer":answer_text,
        "citations":citations,
        "supported":True
    }        

    
        


def print_retrieval_results(results):
    for i,result in enumerate(results,start=1):
        print(f"\n"+"="*60)
        print(f"Result {i}")
        print(f"Document:{result['doc_name']}")
        print(f"Score:{result['score']:.4f}")
        print(f"Text:{result['text']}") 



if __name__=="__main__":
    documents=load_documents()
    print(f"document loaded:{len(documents)}")
    chunks=create_chunks(documents)
    print(f"chunks created:{len(chunks)}")

    retriever = Retriever(chunks)
    print("retriever ready")

    question="what are fuel charges?"
    print("\nQuestion")

    result= answer(question)
    print("question:",question)
    print("answer:",result['answer'])
    print("supported:",result['supported'])
    print("citations:",result['citations']  )

    # for i,chunk in enumerate(chunks[:5]):
    #     print("\n"+"="*60)
    #     print(f"Chunk {i+1}")
    #     print(f"Document:{chunk['doc_name']}")
    #     print(f"Text:{chunk['text']}")

    # for document in documents:
    #     print(document["doc_name"])


    
    