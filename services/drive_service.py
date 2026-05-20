import io
from pathlib import Path
from typing import Dict, List

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
SUPPORTED_MIME_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
}


def _ensure_extension(name: str, mime_type: str) -> str:
    extension = SUPPORTED_MIME_TYPES.get(mime_type)
    if extension and not name.lower().endswith(extension):
        return f"{name}{extension}"
    return name


def authenticate_drive(credentials_file: str, token_file: str):
    creds = None
    token_path = Path(token_file)

    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(credentials_file, SCOPES)
            creds = flow.run_local_server(port=0)

        token_path.write_text(creds.to_json(), encoding="utf-8")

    return build("drive", "v3", credentials=creds)


def list_supported_files(drive_service, folder_id: str) -> List[Dict[str, str]]:
    mime_filter = " or ".join([f"mimeType='{mime}'" for mime in SUPPORTED_MIME_TYPES])
    query = f"'{folder_id}' in parents and trashed=false and ({mime_filter})"

    response = (
        drive_service.files()
        .list(
            q=query,
            pageSize=100,
            fields="files(id,name,mimeType,webViewLink)",
            orderBy="name",
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        )
        .execute()
    )

    files = response.get("files", [])
    for file_obj in files:
        file_obj["name"] = _ensure_extension(file_obj["name"], file_obj["mimeType"])
    return files


def download_file(drive_service, file_id: str, file_name: str, download_dir: Path) -> Path:
    request = drive_service.files().get_media(fileId=file_id)
    file_path = download_dir / file_name
    with file_path.open("wb") as target_file:
        downloader = MediaIoBaseDownload(target_file, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    return file_path
