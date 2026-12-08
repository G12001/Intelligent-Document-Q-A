import uuid

from pathlib import Path


class FileStorageService:

    def __init__(self):
        self.storage_directory = Path(
            "./storage/uploads"
        ).resolve()

        self.storage_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    async def save_file(self, upload_file):

        extension = Path(
            upload_file.filename
        ).suffix.lower()

        storage_filename = (
            f"{uuid.uuid4()}{extension}"
        )

        file_path = (
            self.storage_directory / storage_filename
        )

        content = await upload_file.read()

        file_path.write_bytes(content)

        return {
            "storage_filename": storage_filename,
            "storage_path": str(file_path),
            "file_size": len(content)
        }

    def delete_file(self, storage_filename: str):

        file_path = (
            self.storage_directory / storage_filename
        ).resolve()

        # Ensure the path stays inside our storage directory
        if file_path.parent != self.storage_directory:
            raise ValueError("Invalid storage filename")

        if file_path.exists():
            file_path.unlink()
