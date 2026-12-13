"""Script d'ingestion des documents sources (PDF, Markdown, TXT) vers ChromaDB.

Usage :
    python -m src.ingest
    python -m src.ingest --reset
    python -m src.ingest --data-dir data --reset
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import DOMAIN_FOLDERS, Settings, get_logger, get_settings, log_event
from src.rag.vectorstore import get_vectorstore, reset_collection

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def infer_doc_type(file_path: Path) -> str:
    """Déduit une catégorie documentaire normalisée à partir du nom de fichier."""
    name = file_path.stem.lower()
    if "cours" in name:
        return "cours"
    if "td" in name or "tp" in name:
        return "td"
    if "examen" in name or "corrige" in name or "ds" in name:
        return "examen"
    if "reglement" in name:
        return "reglement"
    if "calendrier" in name:
        return "calendrier"
    if "stage" in name or "pfe" in name:
        return "stage_pfe"
    if "catalogue" in name or "filiere" in name:
        return "catalogue_filieres"
    if "parcours" in name or "debouche" in name:
        return "debouches"
    return "document"


def load_file_documents(file_path: Path, domain: str) -> list[Document]:
    """Charge un fichier PDF, Markdown ou texte en documents LangChain avec métadonnées."""
    suffix = file_path.suffix.lower()
    doc_type = infer_doc_type(file_path)
    docs: list[Document] = []

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            page_num = idx + 1
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "domain": domain,
                        "source_file": file_path.name,
                        "source_path": str(file_path.as_posix()),
                        "page": page_num,
                        "doc_type": doc_type,
                    },
                )
            )
    elif suffix in {".md", ".txt"}:
        content = file_path.read_text(encoding="utf-8").strip()
        if content:
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "domain": domain,
                        "source_file": file_path.name,
                        "source_path": str(file_path.as_posix()),
                        "page": 1,
                        "doc_type": doc_type,
                    },
                )
            )

    return docs


def split_documents(
    documents: list[Document],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Découpe les documents en chunks avec identifiant déterministe et métadonnées."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    return chunks


def _chunk_id(chunk: Document) -> str:
    """Génère un ID déterministe pour éviter les doublons lors d'une ré-ingestion."""
    raw = (
        f"{chunk.metadata.get('domain')}:"
        f"{chunk.metadata.get('source_file')}:"
        f"{chunk.metadata.get('page')}:"
        f"{chunk.metadata.get('chunk_index')}:"
        f"{chunk.page_content[:80]}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def ingest_domain(
    domain: str,
    data_dir: Path,
    reset: bool = False,
    settings: Settings | None = None,
) -> dict[str, int]:
    """Ingère tous les documents d'un domaine dans sa collection ChromaDB dédiée."""
    cfg = settings or get_settings()
    folder = data_dir / DOMAIN_FOLDERS[domain]
    folder.mkdir(parents=True, exist_ok=True)

    if reset:
        reset_collection(domain=domain, settings=cfg)

    files = sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    raw_docs: list[Document] = []
    for file_path in files:
        raw_docs.extend(load_file_documents(file_path, domain=domain))

    chunks = split_documents(
        raw_docs,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    if chunks:
        vectorstore = get_vectorstore(domain=domain, settings=cfg)
        ids = [_chunk_id(c) for c in chunks]
        vectorstore.add_documents(documents=chunks, ids=ids)

    stats = {
        "files": len(files),
        "pages": len(raw_docs),
        "chunks": len(chunks),
    }
    log_event(logger, 20, "Ingestion domaine terminée", domain=domain, **stats)
    return stats


def ingest_all(
    data_dir: Path | None = None,
    reset: bool = False,
    settings: Settings | None = None,
) -> dict[str, dict[str, int]]:
    """Ingère les 3 domaines (pédagogique, administratif, orientation)."""
    cfg = settings or get_settings()
    resolved_dir = data_dir or cfg.data_dir
    summary: dict[str, dict[str, int]] = {}
    for domain in DOMAIN_FOLDERS:
        summary[domain] = ingest_domain(
            domain=domain,
            data_dir=resolved_dir,
            reset=reset,
            settings=cfg,
        )
    return summary


def main() -> None:
    """Point d'entrée CLI pour `python -m src.ingest`."""
    parser = argparse.ArgumentParser(
        description="Ingestion des documents universitaires dans ChromaDB (1 collection par agent)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Répertoire racine des données (défaut: DATA_DIR dans .env).",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Réinitialise les collections ChromaDB avant l'indexation.",
    )
    args = parser.parse_args()

    summary = ingest_all(data_dir=args.data_dir, reset=args.reset)
    print("\n=== Résumé de l'ingestion ===")
    for domain, stats in summary.items():
        print(
            f"- {domain:<14} : {stats['files']} fichiers | "
            f"{stats['pages']} pages/docs | {stats['chunks']} chunks indexés"
        )


if __name__ == "__main__":
    main()
