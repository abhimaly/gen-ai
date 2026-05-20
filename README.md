# Google Drive Document Summarizer (Flask)

Simple application that authenticates with Google Drive, reads documents from a folder (`.pdf`, `.docx`, `.txt`), summarizes each document with OpenAI, shows results in a styled web table, and provides a downloadable CSV report.

## Features

- OAuth2 authentication with Google Drive (`drive.readonly` scope)
- Lists and downloads supported files from a target folder
- Extracts text from:
  - PDF (PyMuPDF)
  - DOCX (`python-docx`)
  - TXT (built-in reader)
- Summarizes each document using OpenAI GPT
- Renders summaries in a styled HTML table with file links
- Exports summary report as CSV

## Project Structure

```text
.
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── services/
│   ├── drive_service.py
│   ├── parser_service.py
│   └── summarizer_service.py
├── templates/
│   └── index.html
├── static/
│   └── styles.css
└── downloads/
```

## Prerequisites

- Python 3.10+
- Google Cloud OAuth Client credentials (`credentials.json`)
- OpenAI API key

## Setup

1. Clone the repository and enter it.
2. Create and activate a virtual environment.
3. Install dependencies.
4. Configure environment variables.
5. Add `credentials.json` from Google Cloud Console to project root.

### 1) Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Configure env

```bash
cp .env.example .env
```

Update `.env` with:

- `OPENAI_API_KEY`
- `GOOGLE_DRIVE_FOLDER_ID` (you can hardcode/mock for testing)
- optional: `OPENAI_MODEL`

### 4) Add Google OAuth credentials

- In Google Cloud Console, create OAuth client credentials (Desktop App).
- Download the JSON file and place it as `credentials.json` in project root.
- First run opens browser for consent; token is stored in `token.json`.

## Run

```bash
python app.py
```

Open:

- `http://127.0.0.1:5001`

## Usage

1. Enter a Google Drive folder ID.
2. Click **Fetch & Summarize**.
3. Review table columns:
   - File name
   - MIME type
   - Drive/local file links
   - 5–10 sentence summary
4. Click **Download CSV Report**.

## Notes

- Supported file types: `.pdf`, `.docx`, `.txt`
- Summarizer trims long docs using `MAX_CHARS_FOR_SUMMARY` from `.env`
- Downloaded files are saved under `downloads/`

## Deliverables Mapping

- Google Drive integration: `services/drive_service.py`
- Document parsing logic: `services/parser_service.py`
- AI summarization: `services/summarizer_service.py`
- Output rendering and report: `app.py`, `templates/index.html`, `static/styles.css`
