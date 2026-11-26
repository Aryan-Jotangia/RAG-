import os
import sys
import uuid
import json
import logfire

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embeddings import embed_batch, get_embeddings_dim
from app.ingestion.chucking.splitter import chunk_text
from app.ingestion.loaders.office import parse_office
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.ingestion.loaders.html import parse_html

logfire.configure(service_name="enterprise-ingestion-service",send_to_logfire=True)

PROCESSED_DATA_DIR = "processed_data"
# Initialize Qdrant client
qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY
)

def save_processed_locally(data: dict,source_type: str, filename: str)->str:
    """
    Save processed chunks metadata as JSON in processed_dat/<source_type>/ directory.
    """
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder,f"{filename}.json")
    with open(dest, 'w', encoding='utf-8') as f:
    
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    return dest



def process_file(file_path: str,filename: str,source_type: str):
    """Parse -> chunk -> save locally -> embed ->index in Qdrant."""
    with logfire.span("Processing File", filename=file_path, source_type=source_type):
        try:
            # 1. Extraction of text from the file
            ext = filename.lower().rsplit(".",1)[-1]
            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in (".docx", ".pptx"):
                full_text = parse_office(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            else:
                logfire.warning(f"Unsupported file type for {filename}. Skipping.")
                return

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename}. Skipping.")
                return

            # Step 2: Chunk the text
            chunks = chunk_text(full_text)
            if not chunks:
                logfire.warning(f"No chunks created from {filename}. Skipping.")
                return

            # Step 3: Saved processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks
            }
            
            # Step 4: Save processed data locally
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Processed data saved locally at -> {local_path}")  

            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_batch(chunks)
                points = [ 
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={
                            "text": chunk,
                            "source": filename,
                            "source_type": source_type,
                        } )
                for chunk, vector in zip(chunks, embeddings)
                ]

            # Step 5: Upsert to Qdrant
            qdrant_client.upsert(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                points=points
            )

            logfire.info(f"Indexed {len(points)} points to Qdrant from {filename}.") 
            
        except Exception as e:
            logfire.error(f"Failed to process {filename}: {e}")



    
def process_directory(dir_path: str,source_type: str):
    """Process all files in a directory."""
    with logfire.span("Scanning Directory", path =dir_path, source_type=source_type):
        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            file_path = os.path.join(dir_path, filename)
            process_file(file_path, filename, source_type)

def run_universal_ingestion(base_dir: str, explicit_source_type: str=None, wipe :bool=False):
    """Scan base_dir, map sub-folders to sourcetypes, and ingest all the documents. 
    Pass --wipe to drop and recreate the Qdrant collection before ingestion."""

    with logfire.span("Universal Ingestion", base_dir=base_dir, explicit_source_type=explicit_source_type, wipe=wipe):
        # Recreate collection - dimensions resolved at runtime after embedding model probe 
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION_NAME):
            dim = get_embeddings_dim()
            qdrant_client.recreate_collection(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
            )
            logfire.info(f"Created Qdrant collection '{settings.QDRANT_COLLECTION_NAME}' "
                            f"({dim}-dim , Cosine)."

            )
        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))]
        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No sub-folders found - processing '{base_dir}' as '{source_type}' source type.")
            process_directory(base_dir, source_type)
        else:   
            for subdir in subdirs:
                subdir_path = os.path.join(base_dir, subdir)
                source_type = explicit_source_type if explicit_source_type else subdir.lower()
                logfire.info(f"Processing '{subdir_path}' as '{source_type}' source type.")
                process_directory(subdir_path, source_type)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")