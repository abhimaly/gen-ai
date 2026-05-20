import csv
import io
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, redirect, render_template, request, send_from_directory, url_for

from config import (
    DOWNLOAD_DIR,
    FLASK_SECRET_KEY,
    GOOGLE_CREDENTIALS_FILE,
    GOOGLE_DRIVE_FOLDER_ID,
    GOOGLE_TOKEN_FILE,
    MAX_CHARS_FOR_SUMMARY,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)
from services.drive_service import authenticate_drive, download_file, list_supported_files
from services.parser_service import extract_text
from services.summarizer_service import summarize_text

app = Flask(__name__)
app.config["SECRET_KEY"] = FLASK_SECRET_KEY

LATEST_RESULTS = []


@app.route("/", methods=["GET", "POST"])
def index():
    global LATEST_RESULTS

    results = []
    error = ""
    folder_id = request.form.get("folder_id", GOOGLE_DRIVE_FOLDER_ID).strip() if request.method == "POST" else GOOGLE_DRIVE_FOLDER_ID

    if request.method == "POST":
        if not OPENAI_API_KEY:
            error = "OPENAI_API_KEY is missing. Add it to your .env file."
        elif not folder_id:
            error = "Google Drive folder ID is required."
        else:
            try:
                drive_service = authenticate_drive(GOOGLE_CREDENTIALS_FILE, GOOGLE_TOKEN_FILE)
                files = list_supported_files(drive_service, folder_id)

                if not files:
                    error = "No supported files found (.pdf, .docx, .txt)."
                else:
                    for file_obj in files:
                        local_path = download_file(
                            drive_service=drive_service,
                            file_id=file_obj["id"],
                            file_name=file_obj["name"],
                            download_dir=DOWNLOAD_DIR,
                        )

                        document_text = extract_text(local_path)
                        summary = summarize_text(
                            text=document_text,
                            api_key=OPENAI_API_KEY,
                            model=OPENAI_MODEL,
                            max_chars=MAX_CHARS_FOR_SUMMARY,
                        )

                        results.append(
                            {
                                "name": file_obj["name"],
                                "mime_type": file_obj["mimeType"],
                                "drive_link": file_obj.get("webViewLink", ""),
                                "local_link": url_for("download_local_file", filename=file_obj["name"]),
                                "summary": summary,
                            }
                        )

                    LATEST_RESULTS = results
            except FileNotFoundError:
                error = (
                    f"Google credentials file '{GOOGLE_CREDENTIALS_FILE}' not found. "
                    "Create OAuth credentials and place the file in the project root."
                )
            except Exception as exception:
                import traceback
                print(f"Error occurred: {exception}")
                print(traceback.format_exc())
                error = f"Processing failed: {exception}"

    return render_template(
        "index.html",
        results=results,
        error=error,
        folder_id=folder_id,
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


@app.route("/download/csv")
def download_csv():
    if not LATEST_RESULTS:
        return redirect(url_for("index"))

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["name", "mime_type", "drive_link", "local_link", "summary"])
    writer.writeheader()
    for row in LATEST_RESULTS:
        writer.writerow(row)

    csv_content = output.getvalue()
    output.close()

    return Response(
        csv_content,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=document_summaries.csv"},
    )


@app.route("/files/<path:filename>")
def download_local_file(filename: str):
    return send_from_directory(directory=Path(DOWNLOAD_DIR), path=filename, as_attachment=False)


@app.route("/logout")
def logout():
    token_path = Path(GOOGLE_TOKEN_FILE)
    if token_path.exists():
        token_path.unlink()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
