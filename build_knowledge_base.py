#!/usr/bin/env python3
"""Build knowledge base from medical textbooks into Qdrant.

Uses actual medical textbook content (Harrison's, Robbins, etc.) instead of Q&A pairs
for a proper retrieval-augmented generation (RAG) system.
"""

import json
import re
from pathlib import Path
from typing import Optional
from src.knowledge.retriever import QdrantRetriever, TextChunk


# Textbook metadata with specialty mappings
TEXTBOOK_INFO = {
    "InternalMed_Harrison.txt": {
        "name": "Harrison's Principles of Internal Medicine",
        "short_name": "Harrison",
        "specialties": ["internist", "oncologist"],
        "priority": 1,
    },
    "Pathology_Robbins.txt": {
        "name": "Robbins and Cotran Pathologic Basis of Disease",
        "short_name": "Robbins Pathology",
        "specialties": ["pathologist", "oncologist"],
        "priority": 1,
    },
    "Surgery_Schwartz.txt": {
        "name": "Schwartz's Principles of Surgery",
        "short_name": "Schwartz Surgery",
        "specialties": ["surgeon"],
        "priority": 1,
    },
    "Pharmacology_Katzung.txt": {
        "name": "Katzung Basic & Clinical Pharmacology",
        "short_name": "Katzung Pharmacology",
        "specialties": ["internist", "oncologist"],
        "priority": 2,
    },
    "Anatomy_Gray.txt": {
        "name": "Gray's Anatomy",
        "short_name": "Gray Anatomy",
        "specialties": ["surgeon", "radiologist"],
        "priority": 2,
    },
    "First_Aid_Step1.txt": {
        "name": "First Aid for the USMLE Step 1",
        "short_name": "First Aid Step1",
        "specialties": ["internist"],
        "priority": 2,
    },
    "First_Aid_Step2.txt": {
        "name": "First Aid for the USMLE Step 2 CK",
        "short_name": "First Aid Step2",
        "specialties": ["internist"],
        "priority": 2,
    },
    "Pathoma_Husain.txt": {
        "name": "Pathoma Fundamentals of Pathology",
        "short_name": "Pathoma",
        "specialties": ["pathologist"],
        "priority": 2,
    },
    "Histology_Ross.txt": {
        "name": "Ross Histology: A Text and Atlas",
        "short_name": "Ross Histology",
        "specialties": ["pathologist"],
        "priority": 3,
    },
    "Immunology_Janeway.txt": {
        "name": "Janeway's Immunobiology",
        "short_name": "Janeway Immunology",
        "specialties": ["internist", "oncologist"],
        "priority": 3,
    },
    "Neurology_Adams.txt": {
        "name": "Adams and Victor's Principles of Neurology",
        "short_name": "Adams Neurology",
        "specialties": ["internist"],
        "priority": 2,
    },
    "Pediatrics_Nelson.txt": {
        "name": "Nelson Textbook of Pediatrics",
        "short_name": "Nelson Pediatrics",
        "specialties": ["internist"],
        "priority": 3,
    },
    "Physiology_Levy.txt": {
        "name": "Levy Principles of Physiology",
        "short_name": "Levy Physiology",
        "specialties": ["internist"],
        "priority": 3,
    },
    "Biochemistry_Lippincott.txt": {
        "name": "Lippincott Illustrated Reviews: Biochemistry",
        "short_name": "Lippincott Biochemistry",
        "specialties": ["internist"],
        "priority": 3,
    },
    "Cell_Biology_Alberts.txt": {
        "name": "Molecular Biology of the Cell (Alberts)",
        "short_name": "Alberts Cell Biology",
        "specialties": ["oncologist", "pathologist"],
        "priority": 3,
    },
    "Obstentrics_Williams.txt": {
        "name": "Williams Obstetrics",
        "short_name": "Williams Obstetrics",
        "specialties": ["surgeon"],
        "priority": 3,
    },
    "Gynecology_Novak.txt": {
        "name": "Novak's Gynecology",
        "short_name": "Novak Gynecology",
        "specialties": ["surgeon"],
        "priority": 3,
    },
    "Psichiatry_DSM-5.txt": {
        "name": "DSM-5 Diagnostic and Statistical Manual",
        "short_name": "DSM-5",
        "specialties": ["internist"],
        "priority": 3,
    },
}


def clean_text(text: str) -> str:
    """Clean and normalize text."""
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove page numbers and headers
    text = re.sub(r'\b(Chapter|CHAPTER)\s+\d+\b', '', text)
    text = re.sub(r'\bPage\s+\d+\b', '', text, flags=re.IGNORECASE)
    # Remove figure references
    text = re.sub(r'\((?:Fig|Figure|Table)\.\s*[\d\-]+[a-zA-Z]?\)', '', text, flags=re.IGNORECASE)
    return text.strip()


def chunk_textbook(
    text: str,
    source: str,
    chunk_size: int = 1000,
    overlap: int = 200,
    min_chunk_size: int = 200
) -> list[TextChunk]:
    """Chunk textbook into overlapping segments.

    Args:
        text: Full textbook text
        source: Source name for metadata
        chunk_size: Target chunk size in characters
        overlap: Overlap between chunks
        min_chunk_size: Minimum chunk size to include

    Returns:
        List of TextChunk objects
    """
    chunks = []

    # Split into paragraphs first
    paragraphs = re.split(r'\n\s*\n', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    current_chunk = ""
    chunk_idx = 0

    for para in paragraphs:
        para = clean_text(para)

        if not para or len(para) < 50:
            continue

        # If adding this paragraph exceeds chunk size, save current and start new
        if len(current_chunk) + len(para) > chunk_size and len(current_chunk) >= min_chunk_size:
            chunks.append(TextChunk(
                id=f"{source.replace(' ', '_')}_{chunk_idx}",
                text=current_chunk.strip(),
                source=source,
                metadata={"chunk_idx": chunk_idx}
            ))
            chunk_idx += 1

            # Keep overlap from end of current chunk
            if overlap > 0:
                words = current_chunk.split()
                overlap_words = words[-overlap // 5:] if len(words) > overlap // 5 else words
                current_chunk = " ".join(overlap_words) + " " + para
            else:
                current_chunk = para
        else:
            current_chunk = current_chunk + " " + para if current_chunk else para

    # Don't forget the last chunk
    if len(current_chunk) >= min_chunk_size:
        chunks.append(TextChunk(
            id=f"{source.replace(' ', '_')}_{chunk_idx}",
            text=current_chunk.strip(),
            source=source,
            metadata={"chunk_idx": chunk_idx}
        ))

    return chunks


def load_textbook(path: Path, info: dict, max_chunks: Optional[int] = None) -> list[TextChunk]:
    """Load and chunk a medical textbook.

    Args:
        path: Path to textbook file
        info: Textbook metadata
        max_chunks: Maximum chunks to extract (for large books)

    Returns:
        List of TextChunk objects
    """
    if not path.exists():
        print(f"  Warning: {path.name} not found")
        return []

    print(f"  Loading {info['short_name']}...")

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Chunk the textbook
    chunks = chunk_textbook(
        text=text,
        source=info["short_name"],
        chunk_size=1200,  # ~300 tokens
        overlap=200
    )

    # Limit chunks for very large textbooks
    if max_chunks and len(chunks) > max_chunks:
        # Sample evenly across the textbook
        step = len(chunks) // max_chunks
        chunks = chunks[::step][:max_chunks]
        print(f"    Sampled {len(chunks)} chunks (from {len(chunks) * step})")
    else:
        print(f"    Generated {len(chunks)} chunks")

    return chunks


def load_ddxplus_conditions(path: str) -> list[TextChunk]:
    """Load DDXPlus conditions as supplementary knowledge."""
    chunks = []
    path = Path(path)

    if not path.exists():
        print(f"  Warning: {path} not found")
        return chunks

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for idx, (name, info) in enumerate(data.items()):
        # Format condition as knowledge text
        text = f"Medical Condition: {name}. "
        text += f"ICD-10 Code: {info.get('icd10-id', 'N/A')}. "
        text += f"Severity: {info.get('severity', 'N/A')}. "

        symptoms = info.get("symptoms", {})
        if symptoms:
            sym_names = list(symptoms.keys())[:10]
            text += f"Common symptoms include: {', '.join(sym_names)}. "

        antecedents = info.get("antecedents", {})
        if antecedents:
            ant_names = list(antecedents.keys())[:5]
            text += f"Risk factors include: {', '.join(ant_names)}."

        chunk = TextChunk(
            id=f"ddxplus_{idx}",
            text=text,
            source="DDXPlus",
            metadata={"icd10": info.get("icd10-id", ""), "severity": info.get("severity", "")}
        )
        chunks.append(chunk)

    print(f"  Loaded {len(chunks)} DDXPlus conditions")
    return chunks


def build_knowledge_base(
    textbook_dir: str = "data/knowledge/textbooks",
    storage_path: str = "data/knowledge/qdrant_storage",
    max_chunks_per_book: Optional[int] = 3000,
    include_ddxplus: bool = True
):
    """Build knowledge base from medical textbooks.

    Args:
        textbook_dir: Directory containing textbook files
        storage_path: Path for Qdrant storage
        max_chunks_per_book: Maximum chunks per textbook (None for unlimited)
        include_ddxplus: Include DDXPlus condition database
    """
    print("=" * 60)
    print("Building Medical Knowledge Base from Textbooks")
    print("=" * 60)

    textbook_path = Path(textbook_dir)
    if not textbook_path.exists():
        print(f"Error: Textbook directory not found: {textbook_dir}")
        return

    # Initialize Qdrant retriever with local storage
    retriever = QdrantRetriever(mode="local", path=storage_path)

    # Recreate collection
    retriever.create_collection(recreate=True)

    all_chunks = []
    source_stats = {}

    # Load textbooks by priority
    print("\nLoading textbooks...")
    sorted_books = sorted(TEXTBOOK_INFO.items(), key=lambda x: x[1]["priority"])

    for filename, info in sorted_books:
        filepath = textbook_path / filename
        chunks = load_textbook(filepath, info, max_chunks=max_chunks_per_book)
        all_chunks.extend(chunks)
        source_stats[info["short_name"]] = len(chunks)

    # Load DDXPlus conditions
    if include_ddxplus:
        print("\nLoading supplementary sources...")
        ddxplus_path = "data/validation/ddxplus/release_conditions.json"
        ddxplus_chunks = load_ddxplus_conditions(ddxplus_path)
        all_chunks.extend(ddxplus_chunks)
        source_stats["DDXPlus"] = len(ddxplus_chunks)

    print(f"\n{'='*60}")
    print(f"Total chunks to index: {len(all_chunks)}")
    print(f"{'='*60}")

    # Print source statistics
    print("\nChunks by source:")
    for source, count in sorted(source_stats.items(), key=lambda x: -x[1]):
        print(f"  {source}: {count}")

    if all_chunks:
        print("\nIndexing chunks into Qdrant...")
        retriever.add_chunks(all_chunks, batch_size=100)

        # Save chunks to JSON for backup
        retriever.save_to_json(f"{storage_path}/chunks.json")

    # Print collection info
    info = retriever.get_collection_info()
    print(f"\nCollection info: {info}")

    # Test retrieval
    print("\n" + "=" * 60)
    print("Testing Retrieval")
    print("=" * 60)

    test_queries = [
        "What is the treatment for non-small cell lung cancer?",
        "Symptoms and diagnosis of spontaneous pneumothorax",
        "Pathophysiology of type 2 diabetes mellitus",
        "Surgical approach for appendicitis",
        "Histological features of adenocarcinoma"
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        results = retriever.retrieve(query, top_k=3)
        for r in results:
            print(f"  [{r.rank}] Score: {r.score:.3f} | {r.chunk.source}")
            print(f"      {r.chunk.text[:100]}...")

    print("\n" + "=" * 60)
    print("Knowledge Base Build Complete!")
    print("=" * 60)

    return retriever


def update_role_sources():
    """Print recommended role-source mappings based on textbooks."""
    print("\nRecommended role-source mappings:")
    print("-" * 40)

    role_sources = {}
    for filename, info in TEXTBOOK_INFO.items():
        for specialty in info["specialties"]:
            if specialty not in role_sources:
                role_sources[specialty] = []
            role_sources[specialty].append(info["short_name"])

    for role, sources in sorted(role_sources.items()):
        print(f"\n{role.title()}:")
        for src in sources:
            print(f"  - {src}")

    return role_sources


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build medical knowledge base")
    parser.add_argument("--textbook-dir", default="data/knowledge/textbooks",
                        help="Directory containing textbook files")
    parser.add_argument("--storage-path", default="data/knowledge/qdrant_storage",
                        help="Path for Qdrant storage")
    parser.add_argument("--max-chunks", type=int, default=3000,
                        help="Maximum chunks per textbook")
    parser.add_argument("--no-ddxplus", action="store_true",
                        help="Exclude DDXPlus conditions")
    parser.add_argument("--show-mappings", action="store_true",
                        help="Show role-source mappings and exit")

    args = parser.parse_args()

    if args.show_mappings:
        update_role_sources()
    else:
        build_knowledge_base(
            textbook_dir=args.textbook_dir,
            storage_path=args.storage_path,
            max_chunks_per_book=args.max_chunks,
            include_ddxplus=not args.no_ddxplus
        )
