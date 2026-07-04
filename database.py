import sqlite3
import json
import os
import numpy as np

DB_FILE = os.path.join(os.path.dirname(__file__), "data", "library.db")

def get_connection():
    # Ensure data directory exists
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    
    # 1. Documents Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        format TEXT NOT NULL,
        file_path TEXT NOT NULL,
        added_at TEXT NOT NULL,
        last_opened_at TEXT
    )
    """)
    
    # 2. Chunks Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL,
        page_number INTEGER,
        cfi TEXT,
        text_content TEXT NOT NULL,
        section_path TEXT,
        embedding BLOB NOT NULL,
        FOREIGN KEY (doc_id) REFERENCES documents (id) ON DELETE CASCADE
    )
    """)
    
    # Create indexes for performance
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id)")
    
    # 3. FTS5 Virtual Table for Lexical Search (SQLite Full Text Search)
    try:
        cursor.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            chunk_id UNINDEXED,
            text_content
        )
        """)
    except sqlite3.OperationalError as e:
        print(f"FTS5 setup failed (falling back without FTS5): {e}")
        # If FTS5 is not compiled in SQLite, we won't crash, but FTS5 is usually standard.
    
    conn.commit()
    conn.close()

def add_document(doc_id, title, format_type, file_path, added_at):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO documents (id, title, format, file_path, added_at) VALUES (?, ?, ?, ?, ?)",
        (doc_id, title, format_type, file_path, added_at)
    )
    conn.commit()
    conn.close()

def get_all_documents():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) as chunk_count 
        FROM documents d 
        ORDER BY d.added_at DESC
    """)
    rows = cursor.fetchall()
    docs = []
    for row in rows:
        docs.append({
            "id": row["id"],
            "title": row["title"],
            "format": row["format"],
            "filePath": row["file_path"],
            "addedAt": row["added_at"],
            "lastOpenedAt": row["last_opened_at"],
            "chunkCount": row["chunk_count"]
        })
    conn.close()
    return docs

def get_document(doc_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) as chunk_count 
        FROM documents d 
        WHERE d.id = ?
    """, (doc_id,))
    row = cursor.fetchone()
    doc = None
    if row:
        doc = {
            "id": row["id"],
            "title": row["title"],
            "format": row["format"],
            "filePath": row["file_path"],
            "addedAt": row["added_at"],
            "lastOpenedAt": row["last_opened_at"],
            "chunkCount": row["chunk_count"]
        }
    conn.close()
    return doc


def update_document_last_opened(doc_id, last_opened):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE documents SET last_opened_at = ? WHERE id = ?", (last_opened, doc_id))
    conn.commit()
    conn.close()

def delete_document(doc_id):
    conn = get_connection()
    cursor = conn.cursor()
    # Delete chunks
    cursor.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))
    chunk_rows = cursor.fetchall()
    chunk_ids = [r["id"] for r in chunk_rows]
    
    if chunk_ids:
        # Delete from FTS table
        placeholders = ",".join("?" for _ in chunk_ids)
        cursor.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})", chunk_ids)
        
    cursor.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()

def insert_chunks(chunks):
    """
    chunks is a list of dicts:
    {
        "id": str,
        "doc_id": str,
        "page_number": int,
        "cfi": str,
        "text_content": str,
        "section_path": list/str,
        "embedding": list of floats
    }
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    for chunk in chunks:
        # Serialize section path as JSON string
        section_path_str = json.dumps(chunk.get("section_path", []))
        
        # Serialize embedding as float32 binary
        embedding_bytes = np.array(chunk["embedding"], dtype=np.float32).tobytes()
        
        cursor.execute(
            "INSERT INTO chunks (id, doc_id, page_number, cfi, text_content, section_path, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                chunk["id"],
                chunk["doc_id"],
                chunk.get("page_number"),
                chunk.get("cfi"),
                chunk["text_content"],
                section_path_str,
                embedding_bytes
            )
        )
        
        # Insert into FTS
        try:
            cursor.execute(
                "INSERT INTO chunks_fts (chunk_id, text_content) VALUES (?, ?)",
                (chunk["id"], chunk["text_content"])
            )
        except sqlite3.OperationalError:
            pass # fallback if FTS table doesn't exist
            
    conn.commit()
    conn.close()

def search_chunks_vector(doc_id, query_embedding, limit=50):
    """
    Fetches chunks for vector cosine similarity comparison.
    If doc_id is None, searches across all documents!
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    if doc_id:
        cursor.execute(
            "SELECT c.id, c.doc_id, c.page_number, c.cfi, c.text_content, c.section_path, c.embedding, d.title, d.format FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE c.doc_id = ?",
            (doc_id,)
        )
    else:
        cursor.execute(
            "SELECT c.id, c.doc_id, c.page_number, c.cfi, c.text_content, c.section_path, c.embedding, d.title, d.format FROM chunks c JOIN documents d ON c.doc_id = d.id"
        )
        
    rows = cursor.fetchall()
    conn.close()
    
    query_vector = np.array(query_embedding, dtype=np.float32)
    norm_query = np.linalg.norm(query_vector)
    if norm_query == 0:
        norm_query = 1.0
        
    results = []
    for row in rows:
        chunk_vector = np.frombuffer(row["embedding"], dtype=np.float32)
        norm_chunk = np.linalg.norm(chunk_vector)
        if norm_chunk == 0:
            norm_chunk = 1.0
            
        similarity = np.dot(query_vector, chunk_vector) / (norm_query * norm_chunk)
        
        # Convert section_path back from JSON
        try:
            section_path = json.loads(row["section_path"]) if row["section_path"] else []
        except:
            section_path = [row["section_path"]] if row["section_path"] else []
            
        results.append({
            "chunkId": row["id"],
            "docId": row["doc_id"],
            "title": row["title"],
            "format": row["format"],
            "page": row["page_number"],
            "cfiStart": row["cfi"],
            "snippet": row["text_content"],
            "sectionPath": section_path,
            "vectorScore": float(similarity)
        })
        
    # Sort and return top results
    results.sort(key=lambda x: x["vectorScore"], reverse=True)
    return results[:limit]

def search_chunks_lexical(doc_id, query_text, limit=50):
    """
    Performs full-text keyword search using SQLite FTS5.
    If doc_id is None, searches across all documents!
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    # We clean query text for FTS search (remove special query operators to avoid syntax errors)
    cleaned_query = "".join(c if c.isalnum() or c.isspace() else " " for c in query_text).strip()
    if not cleaned_query:
        conn.close()
        return []
        
    # Convert query into term ORs/ANDs or simple phrase search.
    # In SQLite FTS5, we can just search for terms. We will use a simple query syntax:
    # "term1 term2" will search for occurrence.
    
    try:
        if doc_id:
            cursor.execute("""
            SELECT c.id, c.doc_id, c.page_number, c.cfi, c.text_content, c.section_path, d.title, d.format, bm25(chunks_fts) as rank
            FROM chunks_fts f
            JOIN chunks c ON f.chunk_id = c.id
            JOIN documents d ON c.doc_id = d.id
            WHERE c.doc_id = ? AND chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """, (doc_id, cleaned_query, limit))
        else:
            cursor.execute("""
            SELECT c.id, c.doc_id, c.page_number, c.cfi, c.text_content, c.section_path, d.title, d.format, bm25(chunks_fts) as rank
            FROM chunks_fts f
            JOIN chunks c ON f.chunk_id = c.id
            JOIN documents d ON d.id = c.doc_id
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """, (cleaned_query, limit))
            
        rows = cursor.fetchall()
    except sqlite3.OperationalError:
        # Fallback if FTS search fails or is not enabled
        # Do a standard LIKE search
        terms = cleaned_query.split()
        if not terms:
            conn.close()
            return []
        like_clause = " AND ".join("text_content LIKE ?" for _ in terms)
        params = [f"%{t}%" for t in terms]
        if doc_id:
            query = f"SELECT c.id, c.doc_id, c.page_number, c.cfi, c.text_content, c.section_path, d.title, d.format FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE c.doc_id = ? AND {like_clause} LIMIT ?"
            cursor.execute(query, [doc_id] + params + [limit])
        else:
            query = f"SELECT c.id, c.doc_id, c.page_number, c.cfi, c.text_content, c.section_path, d.title, d.format FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE {like_clause} LIMIT ?"
            cursor.execute(query, params + [limit])
        rows = cursor.fetchall()
        # Mock rank since we don't have bm25 score
        rows = [{"rank": -1.0, **dict(row)} for row in rows]
        
    conn.close()
    
    results = []
    for row in rows:
        # bm25 rank is negative where more negative is a better match
        rank_score = -float(row["rank"]) if "rank" in row.keys() else 1.0
        # Normalize score roughly to [0, 1] range for combination (FTS BM25 scores vary)
        normalized_score = min(max(rank_score / 10.0, 0.0), 1.0) if "rank" in row.keys() else 0.5
        
        try:
            section_path = json.loads(row["section_path"]) if row["section_path"] else []
        except:
            section_path = [row["section_path"]] if row["section_path"] else []
            
        results.append({
            "chunkId": row["id"],
            "docId": row["doc_id"],
            "title": row["title"],
            "format": row["format"],
            "page": row["page_number"],
            "cfiStart": row["cfi"],
            "snippet": row["text_content"],
            "sectionPath": section_path,
            "lexicalScore": normalized_score
        })
        
    return results
