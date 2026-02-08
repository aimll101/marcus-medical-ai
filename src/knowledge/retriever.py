"""Knowledge Retriever using Qdrant vector database."""

import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct,
        Filter, FieldCondition, MatchValue
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False


@dataclass
class TextChunk:
    """A chunk of text from knowledge base."""
    id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """A single retrieval result."""
    chunk: TextChunk
    score: float
    rank: int


class QdrantRetriever:
    """Knowledge retriever using Qdrant vector database.

    Supports:
    - In-memory mode (no server needed)
    - Persistent local storage
    - Remote Qdrant server
    """

    COLLECTION_NAME = "medical_knowledge"

    def __init__(
        self,
        mode: str = "memory",  # "memory", "local", "remote"
        path: Optional[str] = None,
        url: Optional[str] = None,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """Initialize Qdrant retriever.

        Args:
            mode: "memory" (in-memory), "local" (persistent), "remote" (server)
            path: Path for local persistent storage
            url: URL for remote Qdrant server
            embedding_model: Sentence transformer model name
        """
        if not QDRANT_AVAILABLE:
            raise ImportError("qdrant-client required. Install: pip install qdrant-client")

        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers required. Install: pip install sentence-transformers")

        self.embedding_model_name = embedding_model
        self._embedding_model = None
        self._embedding_dim = None
        self.chunks = []  # Keep track of chunks for metadata

        # Initialize Qdrant client
        if mode == "memory":
            self.client = QdrantClient(":memory:")
        elif mode == "local":
            storage_path = path or "data/qdrant_storage"
            Path(storage_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=storage_path)
        elif mode == "remote":
            if not url:
                raise ValueError("URL required for remote mode")
            self.client = QdrantClient(url=url)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        print(f"Qdrant initialized in {mode} mode")

    @property
    def embedding_model(self) -> "SentenceTransformer":
        """Lazy load embedding model."""
        if self._embedding_model is None:
            print(f"Loading embedding model: {self.embedding_model_name}")
            self._embedding_model = SentenceTransformer(self.embedding_model_name)
            self._embedding_dim = self._embedding_model.get_sentence_embedding_dimension()
            print(f"Embedding dimension: {self._embedding_dim}")
        return self._embedding_model

    def _get_embedding_dim(self) -> int:
        """Get embedding dimension."""
        if self._embedding_dim is None:
            _ = self.embedding_model  # Trigger lazy load
        return self._embedding_dim

    def _text_to_id(self, text: str) -> str:
        """Generate unique ID from text."""
        return hashlib.md5(text.encode()).hexdigest()[:16]

    def create_collection(self, recreate: bool = False):
        """Create or recreate the collection."""
        if recreate and self.client.collection_exists(self.COLLECTION_NAME):
            self.client.delete_collection(self.COLLECTION_NAME)

        if not self.client.collection_exists(self.COLLECTION_NAME):
            self.client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=self._get_embedding_dim(),
                    distance=Distance.COSINE
                )
            )
            print(f"Created collection: {self.COLLECTION_NAME}")

    def add_chunks(self, chunks: list[TextChunk], batch_size: int = 100):
        """Add chunks to the collection.

        Args:
            chunks: List of TextChunk objects
            batch_size: Batch size for upsert
        """
        self.create_collection()

        # Prepare texts for embedding
        texts = [c.text for c in chunks]

        # Embed in batches
        print(f"Embedding {len(texts)} chunks...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        # Upsert to Qdrant
        points = []
        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            point_id = idx  # Use integer ID
            points.append(PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "chunk_id": chunk.id,
                    **chunk.metadata
                }
            ))
            self.chunks.append(chunk)

        # Batch upsert
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.COLLECTION_NAME,
                points=batch
            )

        print(f"Added {len(points)} chunks to Qdrant")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source_filter: Optional[list[str]] = None,
        min_score: float = 0.0
    ) -> list[RetrievalResult]:
        """Retrieve relevant chunks.

        Args:
            query: Search query
            top_k: Number of results
            source_filter: Only return from these sources
            min_score: Minimum similarity threshold

        Returns:
            List of RetrievalResult
        """
        if not self.client.collection_exists(self.COLLECTION_NAME):
            return []

        # Embed query
        query_embedding = self.embedding_model.encode(query).tolist()

        # Build filter
        query_filter = None
        if source_filter:
            query_filter = Filter(
                should=[
                    FieldCondition(key="source", match=MatchValue(value=src))
                    for src in source_filter
                ]
            )

        # Search using query_points (new API)
        results = self.client.query_points(
            collection_name=self.COLLECTION_NAME,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=min_score if min_score > 0 else None
        )

        # Convert to RetrievalResult
        retrieval_results = []
        for rank, hit in enumerate(results.points, 1):
            chunk = TextChunk(
                id=hit.payload.get("chunk_id", str(hit.id)),
                text=hit.payload.get("text", ""),
                source=hit.payload.get("source", ""),
                metadata={k: v for k, v in hit.payload.items()
                         if k not in ["text", "source", "chunk_id"]}
            )
            retrieval_results.append(RetrievalResult(
                chunk=chunk,
                score=hit.score,
                rank=rank
            ))

        return retrieval_results

    def retrieve_for_question(
        self,
        question: str,
        options: Optional[dict[str, str]] = None,
        top_k: int = 5
    ) -> list[RetrievalResult]:
        """Retrieve for a medical question.

        Args:
            question: Medical question
            options: Answer options
            top_k: Number of results

        Returns:
            List of relevant chunks
        """
        seen_ids = set()
        all_results = []

        # Search with main question
        results = self.retrieve(question, top_k=top_k)
        for r in results:
            if r.chunk.id not in seen_ids:
                seen_ids.add(r.chunk.id)
                all_results.append(r)

        # Also search with options
        if options:
            for opt_text in options.values():
                if len(opt_text) > 20:
                    opt_results = self.retrieve(opt_text, top_k=2)
                    for r in opt_results:
                        if r.chunk.id not in seen_ids:
                            seen_ids.add(r.chunk.id)
                            r.score *= 0.8
                            all_results.append(r)

        # Sort and update ranks
        all_results.sort(key=lambda x: x.score, reverse=True)
        for i, r in enumerate(all_results):
            r.rank = i + 1

        return all_results[:top_k * 2]

    def format_context(
        self,
        results: list[RetrievalResult],
        max_tokens: int = 2000,
        include_source: bool = True
    ) -> str:
        """Format results as context string."""
        if not results:
            return ""

        parts = []
        total_chars = 0
        max_chars = max_tokens * 4

        for r in results:
            if include_source:
                part = f"[{r.chunk.source}]\n{r.chunk.text}\n"
            else:
                part = f"{r.chunk.text}\n"

            if total_chars + len(part) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 100:
                    part = part[:remaining] + "..."
                    parts.append(part)
                break

            parts.append(part)
            total_chars += len(part)

        return "\n---\n".join(parts)

    def get_role_specific_sources(self, role: str) -> list[str]:
        """Get sources relevant to a medical role.

        Maps specialist roles to their most relevant textbook sources.
        Sources are ordered by priority/relevance.
        """
        role_sources = {
            # Oncologist: cancer biology, pathology, pharmacology, internal medicine
            "Oncologist": [
                "Harrison",
                "Robbins Pathology",
                "Katzung Pharmacology",
                "Alberts Cell Biology",
                "Janeway Immunology",
            ],
            # Radiologist: anatomy, pathology, internal medicine
            "Radiologist": [
                "Gray Anatomy",
                "Harrison",
                "Robbins Pathology",
            ],
            # Surgeon: surgery, anatomy, obstetrics/gynecology
            "Surgeon": [
                "Schwartz Surgery",
                "Gray Anatomy",
                "Harrison",
                "Williams Obstetrics",
                "Novak Gynecology",
            ],
            # Pathologist: pathology, histology, cell biology
            "Pathologist": [
                "Robbins Pathology",
                "Pathoma",
                "Ross Histology",
                "Alberts Cell Biology",
            ],
            # Internist: broad coverage of internal medicine
            "Internist": [
                "Harrison",
                "First Aid Step1",
                "First Aid Step2",
                "Katzung Pharmacology",
                "Adams Neurology",
                "Nelson Pediatrics",
                "DSM-5",
                "Levy Physiology",
                "Lippincott Biochemistry",
                "Janeway Immunology",
            ],
            # Cardiologist: cardiology, internal medicine, pharmacology
            "Cardiologist": [
                "Harrison",
                "Katzung Pharmacology",
                "Levy Physiology",
                "First Aid Step1",
            ],
            # Neurologist: neurology, internal medicine, anatomy
            "Neurologist": [
                "Adams Neurology",
                "Harrison",
                "Gray Anatomy",
                "Katzung Pharmacology",
                "First Aid Step1",
            ],
            # Psychiatrist: psychiatry, pharmacology
            "Psychiatrist": [
                "DSM-5",
                "Katzung Pharmacology",
                "Harrison",
                "First Aid Step1",
            ],
            # Nephrologist: nephrology, internal medicine, physiology
            "Nephrologist": [
                "Harrison",
                "Levy Physiology",
                "Katzung Pharmacology",
                "First Aid Step1",
            ],
            # Pulmonologist: pulmonology, internal medicine, physiology
            "Pulmonologist": [
                "Harrison",
                "Levy Physiology",
                "Robbins Pathology",
                "First Aid Step1",
            ],
            # Gastroenterologist: GI, hepatology, internal medicine
            "Gastroenterologist": [
                "Harrison",
                "Robbins Pathology",
                "Gray Anatomy",
                "Schwartz Surgery",
                "First Aid Step1",
            ],
            # Endocrinologist: endocrinology, internal medicine, biochemistry
            "Endocrinologist": [
                "Harrison",
                "Lippincott Biochemistry",
                "Katzung Pharmacology",
                "Levy Physiology",
                "First Aid Step1",
            ],
            # Emergency Physician: broad coverage, acute care
            "Emergency_Physician": [
                "Harrison",
                "Schwartz Surgery",
                "First Aid Step2",
                "Katzung Pharmacology",
                "Adams Neurology",
            ],
            # Infectious Disease: microbiology, internal medicine, pharmacology
            "Infectious_Disease": [
                "Harrison",
                "Katzung Pharmacology",
                "Janeway Immunology",
                "Robbins Pathology",
                "First Aid Step1",
            ],
        }
        return role_sources.get(role, [])

    def load_from_json(self, path: str):
        """Load chunks from JSON file."""
        path = Path(path)
        if path.is_dir():
            path = path / "chunks.json"

        if not path.exists():
            print(f"Warning: Index not found at {path}")
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        chunks = []
        for item in data:
            chunk = TextChunk(
                id=item.get("id", ""),
                text=item.get("text", ""),
                source=item.get("source", ""),
                metadata=item.get("metadata", {})
            )
            chunks.append(chunk)

        print(f"Loaded {len(chunks)} chunks from {path}")
        self.add_chunks(chunks)

    def save_to_json(self, path: str):
        """Save chunks to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = [
            {
                "id": c.id,
                "text": c.text,
                "source": c.source,
                "metadata": c.metadata
            }
            for c in self.chunks
        ]

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"Saved {len(self.chunks)} chunks to {path}")

    def get_collection_info(self) -> dict:
        """Get collection statistics."""
        if not self.client.collection_exists(self.COLLECTION_NAME):
            return {"exists": False}

        info = self.client.get_collection(self.COLLECTION_NAME)
        return {
            "exists": True,
            "points_count": info.points_count,
            "status": str(info.status)
        }


# Aliases for compatibility
SimpleRetriever = QdrantRetriever
KnowledgeRetriever = QdrantRetriever


def create_retriever(
    index_path: str = "data/qdrant_storage",
    use_gpu: bool = False,
    mode: str = "memory"
) -> QdrantRetriever:
    """Create a Qdrant retriever.

    Args:
        index_path: Path to knowledge index (JSON chunks location)
        use_gpu: Ignored (for API compatibility)
        mode: "memory", "local", or "remote" (default: memory for concurrent access)

    Returns:
        QdrantRetriever instance
    """
    # For "local" mode, try to use it but fall back to "memory" if locked
    if mode == "local":
        try:
            retriever = QdrantRetriever(mode="local", path=index_path)
            # Test if accessible
            retriever.get_collection_info()
            return retriever
        except Exception:
            print(f"Local storage locked, using in-memory mode with data from {index_path}")
            mode = "memory"

    retriever = QdrantRetriever(mode=mode, path=index_path if mode == "local" else None)

    # Load from JSON chunks if available
    chunks_path = Path(index_path) / "chunks.json"
    if chunks_path.exists():
        retriever.load_from_json(str(chunks_path))

    return retriever


if __name__ == "__main__":
    # Test the retriever with local persistent storage
    print("Testing Qdrant Retriever (local mode)...")

    retriever = QdrantRetriever(mode="local", path="data/qdrant_storage")

    # Add test chunks
    test_chunks = [
        TextChunk(
            id="1",
            text="Lung cancer is the leading cause of cancer death worldwide. Treatment options include surgery, chemotherapy, radiation, and targeted therapy.",
            source="InternalMed Harrison"
        ),
        TextChunk(
            id="2",
            text="Type 2 diabetes is characterized by insulin resistance. First-line treatment is metformin along with lifestyle modifications.",
            source="InternalMed Harrison"
        ),
        TextChunk(
            id="3",
            text="Hypertension is defined as blood pressure above 140/90 mmHg. ACE inhibitors and ARBs are commonly used treatments.",
            source="Pharmacology Katzung"
        ),
    ]

    retriever.add_chunks(test_chunks)

    # Test search
    query = "What is the treatment for lung cancer?"
    results = retriever.retrieve(query, top_k=2)

    print(f"\nQuery: {query}")
    print(f"Results: {len(results)}")
    for r in results:
        print(f"  [{r.rank}] Score: {r.score:.3f} | {r.chunk.source}")
        print(f"      {r.chunk.text[:100]}...")

    # Get collection info
    info = retriever.get_collection_info()
    print(f"\nCollection info: {info}")
