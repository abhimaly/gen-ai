import csv
import io
import json
import hashlib
import os
from datetime import datetime
from pathlib import Path
from werkzeug.utils import secure_filename

from flask import Flask, Response, redirect, render_template, request, send_from_directory, url_for, jsonify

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
from services.summarizer_service import AdvancedSummarizer
from services.vector_db_service import VectorDBService

app = Flask(__name__)
app.config["SECRET_KEY"] = FLASK_SECRET_KEY

# Configure file uploads
UPLOAD_DIR = DOWNLOAD_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB max file size
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}

# Initialize Vector DB (Phase 1 by default)
VECTOR_DB_PHASE = os.getenv("VECTOR_DB_PHASE", "1")
print(f"\nInitializing Vector DB (Phase {VECTOR_DB_PHASE})")
try:
    vector_db = VectorDBService(phase=VECTOR_DB_PHASE)
except Exception as e:
    print(f"Warning: Vector DB initialization failed: {e}")
    print(f"   Continuing with in-memory RAG only")
    vector_db = None

LATEST_RESULTS = []


def allowed_file(filename):
    """Check if file extension is allowed."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    global LATEST_RESULTS

    results = []
    error = ""
    folder_id = request.form.get("folder_id", GOOGLE_DRIVE_FOLDER_ID).strip() if request.method == "POST" else GOOGLE_DRIVE_FOLDER_ID
    summary_style = request.form.get("summary_style", "balanced") if request.method == "POST" else "balanced"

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
                    summarizer = AdvancedSummarizer(OPENAI_API_KEY)
                    
                    for file_obj in files:
                        local_path = download_file(
                            drive_service=drive_service,
                            file_id=file_obj["id"],
                            file_name=file_obj["name"],
                            download_dir=DOWNLOAD_DIR,
                        )

                        document_text = extract_text(local_path)

                        # Use advanced RAG summarizer
                        summary_data = summarizer.summarize_with_rag(
                            text=document_text,
                            model=OPENAI_MODEL,
                            summary_style=summary_style,
                            max_chars=MAX_CHARS_FOR_SUMMARY
                        )

                        results.append(
                            {
                                "name": file_obj["name"],
                                "mime_type": file_obj["mimeType"],
                                "drive_link": file_obj.get("webViewLink", ""),
                                "local_link": url_for("download_local_file", filename=file_obj["name"]),
                                "summary": summary_data.get("summary"),
                                "key_points": summary_data.get("key_points", []),
                                "entities": summary_data.get("entities", {}),
                                "document_type": summary_data.get("document_type"),
                                "rag_used": summary_data.get("rag_used", False),
                            }
                        )

                        # Auto-index to vector DB so future searches and Q&A work without
                        # re-uploading. Deduplication inside index_document makes re-runs safe.
                        if vector_db:
                            doc_id = hashlib.md5(file_obj["id"].encode()).hexdigest()[:16]
                            try:
                                vector_db.index_document(
                                    doc_id=doc_id,
                                    filename=file_obj["name"],
                                    text=document_text,
                                    metadata={
                                        "drive_file_id": file_obj["id"],
                                        "document_type": summary_data.get("document_type", ""),
                                        "indexed_at": datetime.now().isoformat(),
                                    }
                                )
                            except Exception as index_err:
                                print(f"⚠️  Warning: Failed to index {file_obj['name']} to vector DB: {index_err}")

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
        summary_style=summary_style,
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


@app.route("/api/summarize", methods=["POST"])
def api_summarize():
    """
    API endpoint for document summarization.
    
    Request JSON:
    {
        "text": "document text",
        "model": "gpt-4o-mini",  (optional, defaults to config value)
        "style": "balanced",  (optional: balanced, executive, technical, academic, bullets, detailed, structured)
        "max_chars": 12000,  (optional)
        "temperature": 0.2  (optional)
    }
    
    Returns: JSON with summary, key_points, entities, style, etc.
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "Request must be JSON"}), 400
        
        if not data.get("text"):
            return jsonify({"error": "Missing 'text' field"}), 400
        
        # Extract parameters with defaults
        text = data["text"]
        model = data.get("model", OPENAI_MODEL)
        style = data.get("style", "balanced")
        max_chars = int(data.get("max_chars", MAX_CHARS_FOR_SUMMARY))
        temperature = float(data.get("temperature", 0.2))
        
        # Validate style
        valid_styles = ["balanced", "executive", "technical", "academic", "bullets", "detailed", "structured"]
        if style not in valid_styles:
            return jsonify({"error": f"Invalid style. Must be one of: {', '.join(valid_styles)}"}), 400
        
        # Perform summarization
        summarizer = AdvancedSummarizer(OPENAI_API_KEY)
        result = summarizer.summarize_with_rag(
            text=text,
            model=model,
            summary_style=style,
            max_chars=max_chars,
            temperature=temperature
        )
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
def upload_document():
    """
    Upload and index a document to vector DB.
    
    Request: multipart/form-data
    - file: Document file (pdf, docx, txt)
    
    Returns: JSON with doc_id and status
    """
    try:
        if not vector_db:
            return jsonify({"error": "Vector DB not initialized"}), 503
        
        # Check if file is present
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files["file"]
        
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        
        if not allowed_file(file.filename):
            return jsonify({"error": f"File type not supported. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 400
        
        # Save file temporarily
        filename = secure_filename(file.filename)
        file_path = UPLOAD_DIR / filename
        file.save(str(file_path))
        
        # Extract text from file
        try:
            text = extract_text(file_path)
            if not text:
                return jsonify({"error": "Could not extract text from file"}), 400
        except Exception as e:
            return jsonify({"error": f"Text extraction failed: {str(e)}"}), 400
        
        # Stable doc_id based on content so re-uploading the same file deduplicates correctly
        doc_id = hashlib.md5(text.encode()).hexdigest()[:16]
        
        # Index to vector DB
        try:
            vector_db.index_document(
                doc_id=doc_id,
                filename=filename,
                text=text,
                metadata={"uploaded_at": datetime.now().isoformat(), "size": len(text)}
            )
        except Exception as e:
            return jsonify({"error": f"Vector DB indexing failed: {str(e)}"}), 500
        
        return jsonify({
            "status": "success",
            "doc_id": doc_id,
            "filename": filename,
            "chunks": len(text) // 300,  # Approximate
            "message": "Document indexed successfully"
        }), 201
        
    except Exception as e:
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500


@app.route("/api/search", methods=["POST"])
def search_documents():
    """
    Search across indexed documents using semantic similarity.
    
    Request JSON:
    {
        "query": "search query",
        "top_k": 5,
        "doc_filter": "optional_doc_id"
    }
    
    Returns: JSON with similar chunks
    """
    try:
        if not vector_db:
            return jsonify({"error": "Vector DB not initialized"}), 503
        
        data = request.get_json()
        
        if not data or not data.get("query"):
            return jsonify({"error": "Missing 'query' field"}), 400
        
        query = data["query"]
        top_k = int(data.get("top_k", 5))
        doc_filter = data.get("doc_filter")
        
        # Search
        results = vector_db.search_similar(
            query=query,
            top_k=top_k,
            doc_filter=doc_filter
        )
        
        return jsonify({
            "query": query,
            "results": results,
            "count": len(results)
        }), 200
        
    except Exception as e:
        return jsonify({"error": f"Search failed: {str(e)}"}), 500


@app.route("/api/documents", methods=["GET"])
def list_indexed_documents():
    """List all indexed documents in vector DB."""
    try:
        if not vector_db:
            return jsonify({"error": "Vector DB not initialized"}), 503
        
        docs = vector_db.list_documents()
        
        return jsonify({
            "documents": docs,
            "count": len(docs)
        }), 200
        
    except Exception as e:
        return jsonify({"error": f"Failed to list documents: {str(e)}"}), 500


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id: str):
    """Delete a document from vector DB."""
    try:
        if not vector_db:
            return jsonify({"error": "Vector DB not initialized"}), 503
        
        vector_db.delete_document(doc_id)
        
        return jsonify({
            "status": "success",
            "message": f"Document {doc_id} deleted"
        }), 200
        
    except Exception as e:
        return jsonify({"error": f"Delete failed: {str(e)}"}), 500


@app.route("/api/summarize/<doc_id>", methods=["GET"])
def summarize_from_vectordb(doc_id: str):
    """
    Summarize an indexed document using top-k chunks from vector DB.
    
    Query parameters:
    - style: Summary style (default: balanced)
    - model: Model to use (default: configured model)
    - max_chars: Max summary length (default: configured max)
    - temperature: LLM temperature (default: 0.2)
    """
    try:
        if not vector_db:
            return jsonify({"error": "Vector DB not initialized"}), 503
        
        # Get document chunks
        chunks = vector_db.get_document_chunks(doc_id)
        
        if not chunks:
            return jsonify({"error": f"Document {doc_id} not found"}), 404
        
        # Reconstruct document from chunks
        full_text = "\n\n".join([chunk["text"] for chunk in chunks])
        
        # Get parameters
        style = request.args.get("style", "balanced")
        model = request.args.get("model", OPENAI_MODEL)
        max_chars = int(request.args.get("max_chars", MAX_CHARS_FOR_SUMMARY))
        temperature = float(request.args.get("temperature", 0.2))
        
        # Validate style
        valid_styles = ["balanced", "executive", "technical", "academic", "bullets", "detailed", "structured"]
        if style not in valid_styles:
            return jsonify({"error": f"Invalid style. Must be one of: {', '.join(valid_styles)}"}), 400
        
        # Perform summarization
        summarizer = AdvancedSummarizer(OPENAI_API_KEY)
        result = summarizer.summarize_with_rag(
            text=full_text,
            model=model,
            summary_style=style,
            max_chars=max_chars,
            temperature=temperature
        )
        
        result["doc_id"] = doc_id
        result["chunks_count"] = len(chunks)
        result["source"] = "vector_db"
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({"error": f"Summarization failed: {str(e)}"}), 500


@app.route("/api/ask", methods=["POST"])
def ask_documents():
    """
    Answer a natural language question using RAG over indexed documents.

    Request JSON:
    {
        "question": "What are the key findings?",
        "doc_filter": "optional_doc_id",  // limit search to one document
        "top_k": 5                         // number of chunks to retrieve (default 5)
    }

    Returns:
    {
        "question": "...",
        "answer": "...",
        "sources": [{"filename": "...", "score": 0.9, "excerpt": "..."}],
        "chunks_used": 5
    }
    """
    try:
        if not vector_db:
            return jsonify({"error": "Vector DB not initialized"}), 503

        data = request.get_json()
        if not data or not data.get("question"):
            return jsonify({"error": "Missing 'question' field"}), 400

        if not OPENAI_API_KEY:
            return jsonify({"error": "OPENAI_API_KEY not configured"}), 503

        question = data["question"]
        doc_filter = data.get("doc_filter")
        top_k = int(data.get("top_k", 5))

        # Retrieve the most semantically relevant chunks
        chunks = vector_db.search_similar(query=question, top_k=top_k, doc_filter=doc_filter)

        if not chunks:
            return jsonify({
                "error": "No indexed documents found. Process a Drive folder or upload documents via /api/upload first."
            }), 404

        # Build context with source attribution for each chunk
        context = "\n\n---\n\n".join([
            f"[Source: {c['metadata'].get('filename', 'unknown')}]\n{c['text']}"
            for c in chunks
        ])

        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)

        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant answering questions about documents. "
                        "Use only the provided document excerpts to answer the question. "
                        "If the answer is not in the excerpts, say so clearly. "
                        "Cite the source document(s) in your answer."
                    )
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nDocument excerpts:\n{context}"
                }
            ],
            temperature=0.2
        )

        answer = response.choices[0].message.content.strip()

        return jsonify({
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "filename": c["metadata"].get("filename", "unknown"),
                    "score": round(c["score"], 4),
                    "excerpt": c["text"][:200] + "..." if len(c["text"]) > 200 else c["text"]
                }
                for c in chunks
            ],
            "chunks_used": len(chunks)
        }), 200

    except Exception as e:
        return jsonify({"error": f"Q&A failed: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
