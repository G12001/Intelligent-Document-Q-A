import os
import uuid

from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.document_service import DocumentService
from app.services.chunking_service import ChunkingService
from app.services.vector_store_service import VectorStoreService

router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

document_service = DocumentService()
chunking_service = ChunkingService(1000, 200)
vector_store_service = VectorStoreService()

UPLOAD_DIR = "storage/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF & DOCX files are supported"
        )

    filename = f"{uuid.uuid4()}{extension}"

    file_path = os.path.join(UPLOAD_DIR, filename)

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=404,
                detail="Uploaded file is empty"
            )

        with open(file_path, "wb") as f:
            f.write(content)

        if extension == ".pdf":
            pass
            extracted = document_service.extract_pdf(file_path)
        else:
            extracted = document_service.extract_docx(file_path)

        document_id = str(uuid.uuid4())

        chunks = chunking_service.create_chunks(
            document=extracted,
            document_id=document_id
        )

        stored_count = vector_store_service.add_chunks(chunks)

        return {
            "message": "Document processed successfully",
            "document_id": document_id,
            "total_pages": extracted.total_pages,
            "total_chunks": len(chunks),
            "stored_chunks": stored_count
        }
    except HTTPException:
        raise

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(e)}"
        )

    finally:
        await file.close()
