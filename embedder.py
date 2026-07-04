import os
import sys

_model = None

def get_model():
    global _model
    if _model is not None:
        return _model
        
    try:
        from sentence_transformers import SentenceTransformer
        # Load local embedding model (downloads to huggingface cache folder if not cached)
        # On Windows CPU machines, this runs very fast
        print("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...", flush=True)
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("SentenceTransformer model loaded successfully.", flush=True)
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to load local SentenceTransformer model: {e}", file=sys.stderr, flush=True)
        print("Embeddings generation will fail or require fallback API key.", file=sys.stderr, flush=True)
        # We don't raise immediately, to allow endpoints to start up even if download fails initially.
        
    return _model

def generate_embeddings(texts):
    """
    Generates embedding vectors for a list of text strings.
    Returns a list of lists of floats.
    """
    model = get_model()
    if model is None:
        raise RuntimeError("Embedding model is not loaded. Ensure PyTorch and sentence-transformers are correctly installed.")
        
    # model.encode returns numpy arrays, convert to lists
    embeddings = model.encode(texts, show_progress_bar=False)
    if len(texts) == 1:
        return [embeddings[0].tolist()]
    return [vec.tolist() for vec in embeddings]

def generate_embedding(text):
    """Generates a single embedding list of floats."""
    return generate_embeddings([text])[0]
