import os
import uuid
import json
from datetime import datetime
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import requests

import database
import processor
import embedder

app = FastAPI(title="Personal Read Assistant API")

# Configure CORS so Angular frontend (usually running on port 4200) can talk to us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For dev simplicity. Can narrow down to specific origins if needed.
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "data", "storage")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Path to local configuration file
CONFIG_FILE = os.path.join(os.path.dirname(__file__), "data", "config.json")

# Default model configuration
DEFAULT_CONFIG = {
    "provider": "openai-compatible",
    "apiBaseUrl": os.getenv("CLOUD_API_BASE_URL", "https://api.openai.com/v1"),
    "model": os.getenv("CLOUD_MODEL", "gpt-4.1-mini"),
    "apiKey": os.getenv("CLOUD_API_KEY", "")
}

def load_config():
    if not os.path.exists(CONFIG_FILE):
        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        return DEFAULT_CONFIG
    try:
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    except:
        return DEFAULT_CONFIG

def save_config(config_data):
    with open(CONFIG_FILE, "w") as f:
        json.dump(config_data, f, indent=2)

@app.on_event("startup")
def startup_event():
    # Initialize the SQLite database and indices
    database.init_db()
    # Eagerly load embedding model in the background so search is fast on first request
    try:
        embedder.get_model()
    except Exception as e:
        print(f"Warning: could not eagerly load embedding model: {e}")

@app.get("/api/status")
def get_status():
    config = load_config()
    model_loaded = embedder.get_model() is not None
    
    # Basic check on LLM provider configuration
    configured = bool(config.get("apiKey")) and bool(config.get("apiBaseUrl"))
    message = f"Cloud ready: {config.get('model')}" if configured else "Missing API key or base URL"
    
    return {
        "configured": configured,
        "message": message,
        "embeddingModelReady": model_loaded
    }

@app.get("/api/config")
def get_config():
    return load_config()

@app.post("/api/config")
def update_config(config: dict):
    # Validate structure
    required = ["provider", "apiBaseUrl", "model", "apiKey"]
    if not all(k in config for k in required):
        raise HTTPException(status_code=400, detail="Missing required configuration keys")
    save_config(config)
    return config

@app.get("/api/documents")
def list_documents():
    return database.get_all_documents()

@app.post("/api/documents")
async def upload_document(file: UploadFile = File(...)):
    # Validate extension
    filename = file.filename
    ext = filename.split(".")[-1].lower() if "." in filename else ""
    if ext not in ["pdf", "epub"]:
        raise HTTPException(status_code=400, detail="Only PDF and EPUB files are supported")
        
    # Generate unique ID and save file to local storage
    doc_id = str(uuid.uuid4())
    stored_filename = f"{doc_id}.{ext}"
    stored_path = os.path.join(UPLOAD_DIR, stored_filename)
    
    try:
        with open(stored_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")
        
    # Process file (extract text and chunk)
    try:
        chunks = processor.process_document(doc_id, stored_path, ext)
    except Exception as e:
        # Clean up file on failure
        if os.path.exists(stored_path):
            os.remove(stored_path)
        raise HTTPException(status_code=500, detail=f"Failed to parse and chunk document: {str(e)}")
        
    if not chunks:
        # Clean up file on failure
        if os.path.exists(stored_path):
            os.remove(stored_path)
        raise HTTPException(status_code=422, detail="Document could not be parsed: no readable text found")
        
    # Generate embeddings for each chunk
    try:
        texts = [c["text_content"] for c in chunks]
        embeddings = embedder.generate_embeddings(texts)
        for i, emb in enumerate(embeddings):
            chunks[i]["embedding"] = emb
    except Exception as e:
        # Clean up file on failure
        if os.path.exists(stored_path):
            os.remove(stored_path)
        raise HTTPException(status_code=500, detail=f"Failed to generate embeddings: {str(e)}")
        
    # Store metadata and chunks/embeddings in SQLite database
    added_at = datetime.utcnow().isoformat() + "Z"
    
    # We expose the file streaming endpoint for Angular to view the file
    file_url = f"http://localhost:5000/api/documents/{doc_id}/file"
    
    try:
        database.add_document(doc_id, filename, ext, file_url, added_at)
        database.insert_chunks(chunks)
    except Exception as e:
        # Clean up file on database failure
        if os.path.exists(stored_path):
            os.remove(stored_path)
        raise HTTPException(status_code=500, detail=f"Failed to save document index to database: {str(e)}")
        
    return {
        "id": doc_id,
        "title": filename,
        "format": ext,
        "filePath": file_url,
        "addedAt": added_at
    }

@app.get("/api/documents/{doc_id}/file")
def get_document_file(doc_id: str):
    doc = database.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
        
    # Find the file in storage
    ext = doc["format"]
    stored_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{ext}")
    
    if not os.path.exists(stored_path):
        raise HTTPException(status_code=404, detail="Raw document file missing from storage")
        
    # Stream the file back
    media_type = "application/pdf" if ext == "pdf" else "application/epub+zip"
    return FileResponse(stored_path, media_type=media_type, filename=doc["title"])

@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    doc = database.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
        
    # Delete database records
    database.delete_document(doc_id)
    
    # Delete file from disk
    ext = doc["format"]
    stored_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{ext}")
    if os.path.exists(stored_path):
        os.remove(stored_path)
        
    return {"status": "success", "message": f"Document {doc_id} deleted"}

class QueryRequest(BaseModel):
    query: str
    docId: Optional[str] = None
    limit: Optional[int] = 8

@app.post("/api/query")
def query_library(req: QueryRequest):
    query_text = req.query.strip()
    if not query_text:
        return []
        
    # Generate query embedding
    try:
        query_embedding = embedder.generate_embedding(query_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate query embedding: {str(e)}")
        
    # 1. Fetch vector search matches
    vector_results = database.search_chunks_vector(req.docId, query_embedding, limit=50)
    
    # 2. Fetch lexical search matches
    lexical_results = database.search_chunks_lexical(req.docId, query_text, limit=50)
    
    # 3. Hybrid Combination (Reciprocal Rank Fusion or Combined Score)
    # Combine scores from both paths.
    # If a chunk matches both, score = 0.7 * vectorScore + 0.3 * lexicalScore.
    # Otherwise, score is scaled accordingly.
    combined = {}
    
    # Index vector results
    for rank, item in enumerate(vector_results):
        cid = item["chunkId"]
        combined[cid] = {
            "item": item,
            "v_score": item["vectorScore"],
            "l_score": 0.0,
            "v_rank": rank + 1,
            "l_rank": 999
        }
        
    # Index lexical results
    for rank, item in enumerate(lexical_results):
        cid = item["chunkId"]
        if cid in combined:
            combined[cid]["l_score"] = item["lexicalScore"]
            combined[cid]["l_rank"] = rank + 1
        else:
            # Add to combined
            combined[cid] = {
                "item": item,
                "v_score": 0.0,
                "l_score": item["lexicalScore"],
                "v_rank": 999,
                "l_rank": rank + 1
            }
            
    # Calculate final scores
    final_passages = []
    for cid, data in combined.items():
        v_score = data["v_score"]
        l_score = data["l_score"]
        
        # Combined score calculation
        # If FTS matched strongly (high l_score), we boost vector similarity
        # If it's a vector-only match, we keep the vector score
        if l_score > 0:
            final_score = v_score * 0.7 + l_score * 0.3
        else:
            final_score = v_score * 0.7
            
        item = data["item"]
        
        # Format anchor matching the UI format
        # If cfiStart is present, include it
        # If page is present, include it
        anchor = {
            "docId": item["docId"],
            "format": item["format"],
        }
        if item["page"] is not None:
            anchor["page"] = item["page"]
        if item["cfiStart"] is not None:
            anchor["cfiStart"] = item["cfiStart"]
            
        final_passages.append({
            "chunkId": cid,
            "score": final_score,
            "snippet": item["snippet"],
            "sectionPath": item["sectionPath"],
            "anchor": anchor
        })
        
    # Sort by final score descending
    final_passages.sort(key=lambda x: x["score"], reverse=True)
    
    # Return top results up to limit
    return final_passages[:req.limit]

class GenerateRequest(BaseModel):
    query: str
    passages: List[dict]

@app.post("/api/generate")
def generate_response(req: GenerateRequest):
    config = load_config()
    api_key = config.get("apiKey")
    api_base_url = config.get("apiBaseUrl")
    model = config.get("model")
    
    if not api_key:
        raise HTTPException(status_code=400, detail="Cloud model requires an API key in configuration settings.")
        
    context_snippets = [p["snippet"] for p in req.passages]
    if not context_snippets:
        return {"answer": "No relevant context passages were provided to answer this query."}
        
    # Call OpenAI-compatible chat completion endpoint
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    # Standard reading assistant prompt
    system_prompt = (
        "You are a reading assistant. Using ONLY the provided context passages, write a complete sentence answer. "
        "Only state facts DIRECTLY AND EXPLICITLY written in the passages. Do NOT infer, guess, or assume any relationships "
        "or details not literally present in the text. If the answer is not directly in the passages, say: "
        "Not found in the provided passages."
    )
    
    context_text = "\n\n".join(f"Passage {idx + 1}:\n{text}" for idx, text in enumerate(context_snippets))
    user_prompt = f"User query:\n{req.query}\n\nLibrary passages:\n{context_text}"
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.2
    }
    
    url = f"{api_base_url.rstrip('/')}/chat/completions"
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        if response.status_code != 200:
            raise HTTPException(
                status_code=response.status_code, 
                detail=f"Cloud LLM API error: {response.text}"
            )
            
        data = response.json()
        answer = data["choices"][0]["message"]["content"].strip()
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer from cloud LLM: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Start the server on port 5000
    uvicorn.run("main:app", host="127.0.0.1", port=5000, reload=True)
