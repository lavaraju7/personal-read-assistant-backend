import os
import re
import uuid
from pypdf import PdfReader
from bs4 import BeautifulSoup
import ebooklib
from ebooklib import epub

# Simple recursive text splitter similar to LangChain's RecursiveCharacterTextSplitter
def recursive_character_chunking(text, chunk_size=1000, chunk_overlap=200):
    """
    Chunks a block of text into smaller segments by attempting to split on:
    1. Paragraphs (\n\n)
    2. Newlines (\n)
    3. Sentences (. , ? , !)
    4. Spaces ( )
    """
    if len(text) <= chunk_size:
        return [text]
        
    separators = ["\n\n", "\n", ". ", "? ", "! ", " "]
    chunks = []
    
    # Simple sliding window chunker as fallback or base
    def split_recursively(text_block, current_depth=0):
        if len(text_block) <= chunk_size:
            return [text_block]
            
        if current_depth >= len(separators):
            # If no separators left, hard split on characters
            return [text_block[i:i + chunk_size] for i in range(0, len(text_block), chunk_size - chunk_overlap)]
            
        sep = separators[current_depth]
        parts = text_block.split(sep)
        
        current_chunks = []
        buffer = ""
        
        for part in parts:
            # Re-add separator if it's not a whitespace split
            part_str = part + (sep if current_depth < 3 else "")
            
            if len(buffer) + len(part_str) <= chunk_size:
                buffer += part_str
            else:
                if buffer:
                    current_chunks.append(buffer.strip())
                # If a single part is larger than chunk_size, split it at next depth
                if len(part_str) > chunk_size:
                    current_chunks.extend(split_recursively(part_str, current_depth + 1))
                    buffer = ""
                else:
                    buffer = part_str
                    
        if buffer:
            current_chunks.append(buffer.strip())
            
        return current_chunks

    # Split and merge with overlap
    raw_splits = split_recursively(text, 0)
    
    # Post-process to ensure proper overlapping chunks
    merged_chunks = []
    current_chunk = ""
    
    for split in raw_splits:
        if not current_chunk:
            current_chunk = split
        elif len(current_chunk) + len(split) <= chunk_size:
            current_chunk += " " + split
        else:
            merged_chunks.append(current_chunk)
            # Create overlap
            # Take the last characters of current_chunk up to overlap size
            overlap_text = current_chunk[-chunk_overlap:] if len(current_chunk) > chunk_overlap else current_chunk
            # Try to find a sentence boundary in the overlap to make it look clean
            sentence_start = overlap_text.find(". ")
            if sentence_start != -1 and sentence_start < len(overlap_text) - 10:
                overlap_text = overlap_text[sentence_start + 2:]
                
            current_chunk = overlap_text + " " + split
            
    if current_chunk:
        merged_chunks.append(current_chunk)
        
    return [c.strip() for c in merged_chunks if len(c.strip()) > 30]

def extract_pdf_chunks(doc_id, file_path):
    """
    Parses a PDF file, extracts text page-by-page, and chunks it.
    """
    chunks = []
    reader = PdfReader(file_path)
    
    for page_idx, page in enumerate(reader.pages):
        page_num = page_idx + 1
        text = page.extract_text()
        if not text:
            continue
            
        # Clean text
        # Remove consecutive whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove strange hyphenation line breaks (e.g. read- \n ing -> reading)
        text = re.sub(r'(\w+)-\s+(\w+)', r'\1\2', text)
        
        if not text:
            continue
            
        page_splits = recursive_character_chunking(text, chunk_size=1000, chunk_overlap=200)
        
        for split_idx, split_text in enumerate(page_splits):
            chunk_id = f"{doc_id}-p{page_num}-c{split_idx}"
            chunks.append({
                "id": chunk_id,
                "doc_id": doc_id,
                "page_number": page_num,
                "cfi": None,
                "text_content": split_text,
                "section_path": [f"Page {page_num}"]
            })
            
    return chunks

def extract_epub_chunks(doc_id, file_path):
    """
    Parses an EPUB file, extracts XHTML/HTML items, walks the TOC, and chunks content.
    """
    chunks = []
    
    # Suppress warnings from ebooklib (it uses warnings module)
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning)
    
    book = epub.read_epub(file_path)
    
    # Build item ID -> Title mapping from table of contents if possible
    toc_mapping = {}
    def walk_toc(toc_list, level=0):
        for item in toc_list:
            if isinstance(item, tuple):
                # E.g. (epub.Section('Chapter 1'), [epub.Link('chap1.xhtml', 'Chapter 1', 'id1')])
                section, sub_items = item
                walk_toc(sub_items, level + 1)
            elif isinstance(item, epub.Link):
                href_base = item.href.split('#')[0]
                toc_mapping[href_base] = item.title
                
    walk_toc(book.toc)
    
    # Process items in the EPUB spine order (reading order)
    spine_idx = 0
    for item_ref in book.spine:
        # item_ref is a tuple where the first element is the item ID
        item_id = item_ref[0]
        item = book.get_item_with_id(item_id)
        if not item or item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
            
        spine_idx += 1
        html_content = item.get_content().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(html_content, "html.parser")
        
        # Strip script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
            
        text = soup.get_text()
        text = re.sub(r'\s+', ' ', text).strip()
        
        if not text or len(text) < 50:
            continue
            
        # Determine section title
        href_key = item.file_name.split('#')[0]
        section_title = toc_mapping.get(href_key)
        if not section_title:
            # Try to grab the first h1 or h2
            h1 = soup.find(["h1", "h2", "h3"])
            if h1:
                section_title = h1.get_text().strip()
            else:
                section_title = f"Chapter {spine_idx}"
                
        # Generate CFI base for epubjs navigation matching
        # Typically epubjs uses: epubcfi(/6/spine_index!) where spine_index is 2 * spine_idx (some implementations vary)
        # We can pass spine_idx or item's play_order if available
        cfi_base = f"epubcfi(/6/{2 * spine_idx}!)"
        
        item_splits = recursive_character_chunking(text, chunk_size=1000, chunk_overlap=200)
        
        for split_idx, split_text in enumerate(item_splits):
            chunk_id = f"{doc_id}-s{spine_idx}-c{split_idx}"
            # Add simple cfi offset guess
            cfi = f"{cfi_base}/4/2/1:0" # Simple default offset for navigation
            
            chunks.append({
                "id": chunk_id,
                "doc_id": doc_id,
                "page_number": None,
                "cfi": cfi,
                "text_content": split_text,
                "section_path": [section_title]
            })
            
    return chunks

def process_document(doc_id, file_path, format_type):
    """
    High level entry point to parse a document and split it into chunks.
    """
    if format_type == "pdf":
        return extract_pdf_chunks(doc_id, file_path)
    elif format_type == "epub":
        return extract_epub_chunks(doc_id, file_path)
    else:
        raise ValueError(f"Unsupported format: {format_type}")
