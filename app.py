import os
import json
import uuid
import shutil
from typing import Any

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for
from PyPDF2 import PdfReader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import requests
from werkzeug.utils import secure_filename

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'dev-secret-key')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['DATA_DIR'] = os.path.join(os.path.dirname(__file__), 'data')
app.config['MAX_CONTENT_LENGTH'] = int(os.getenv('MAX_UPLOAD_SIZE', 50 * 1024 * 1024))
app.config['OLLAMA_BASE_URL'] = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['DATA_DIR'], exist_ok=True)

DEFAULT_SETTINGS = {
    'llm_model': os.getenv('OLLAMA_MODEL', 'llama3.2:3b'),
    'embedding_model': os.getenv('OLLAMA_EMBEDDING_MODEL', 'nomic-embed-text:latest'),
    'chunk_size': 300,
    'chunk_overlap': 50,
    'top_k': 6,
    'temperature': 0.2,
    'language': 'en',
    'prompt_template': 'You are a helpful assistant. Answer in {language}. Use the context below to answer the question. If the answer is not in the provided context, say so clearly.\n\nContext:\n{context}\n\nQuestion:\n{question}',
}

ALLOWED_EXTENSIONS = {'pdf'}


@app.before_request
def ensure_session_state() -> None:
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    if 'settings' not in session:
        session['settings'] = dict(DEFAULT_SETTINGS)


def get_session_id() -> str:
    ensure_session_state()
    return session['session_id']


def get_session_root() -> str:
    path = os.path.join(app.config['DATA_DIR'], get_session_id())
    os.makedirs(path, exist_ok=True)
    return path


def get_upload_dir() -> str:
    path = os.path.join(get_session_root(), 'uploads')
    os.makedirs(path, exist_ok=True)
    return path


def get_vector_store_dir() -> str:
    path = os.path.join(get_session_root(), 'vector_store')
    os.makedirs(path, exist_ok=True)
    return path


def get_chat_history_path() -> str:
    return os.path.join(get_session_root(), 'chat_history.json')


def get_user_settings() -> dict[str, Any]:
    settings = dict(DEFAULT_SETTINGS)
    session_settings = session.get('settings') or {}
    settings.update(session_settings)
    settings['chunk_size'] = int(settings.get('chunk_size', DEFAULT_SETTINGS['chunk_size']))
    settings['chunk_overlap'] = int(settings.get('chunk_overlap', DEFAULT_SETTINGS['chunk_overlap']))
    settings['top_k'] = int(settings.get('top_k', DEFAULT_SETTINGS['top_k']))
    settings['temperature'] = float(settings.get('temperature', DEFAULT_SETTINGS['temperature']))
    return settings


def save_user_settings(settings: dict[str, Any]) -> None:
    session['settings'] = settings


def load_chat_history() -> list[dict[str, Any]]:
    path = get_chat_history_path()
    if not os.path.exists(path):
        return []
    try:
        with open(path, 'r', encoding='utf-8') as handle:
            data = json.load(handle)
            return data if isinstance(data, list) else []
    except Exception as exc:
        print(f'Unable to load chat history: {exc}')
        return []


def save_chat_history(history: list[dict[str, Any]]) -> None:
    path = get_chat_history_path()
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(history, handle, indent=2, ensure_ascii=False)


def append_chat_message(role: str, content: str, sources: list[dict[str, Any]] | None = None) -> None:
    history = load_chat_history()
    history.append({
        'role': role,
        'content': content,
        'sources': sources or [],
    })
    save_chat_history(history)


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def build_documents_from_pdfs(upload_dir: str) -> list[Document]:
    documents: list[Document] = []
    for pdf_path in sorted(os.listdir(upload_dir)):
        if not pdf_path.lower().endswith('.pdf'):
            continue
        full_path = os.path.join(upload_dir, pdf_path)
        reader = PdfReader(full_path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ''
            if not text.strip():
                continue
            documents.append(Document(
                page_content=text,
                metadata={'source': pdf_path, 'page': page_number},
            ))
    return documents


def create_vector_store(documents: list[Document], settings: dict[str, Any]) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings['chunk_size'],
        chunk_overlap=settings['chunk_overlap'],
    )
    chunks = splitter.split_documents(documents)
    embeddings = OllamaEmbeddings(model=settings['embedding_model'], base_url=app.config['OLLAMA_BASE_URL'])
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(get_vector_store_dir())
    return vector_store


def load_or_build_vector_store(settings: dict[str, Any]) -> tuple[FAISS, bool]:
    store_dir = get_vector_store_dir()
    index_path = os.path.join(store_dir, 'index.faiss')
    if os.path.exists(index_path):
        try:
            embeddings = OllamaEmbeddings(model=settings['embedding_model'], base_url=app.config['OLLAMA_BASE_URL'])
            store = FAISS.load_local(store_dir, embeddings, allow_dangerous_deserialize=True)
            return store, True
        except Exception as exc:
            print(f'Unable to load vector store from disk: {exc}')
    upload_dir = get_upload_dir()
    documents = build_documents_from_pdfs(upload_dir)
    if not documents:
        raise ValueError('No text content found in uploaded PDFs')
    store = create_vector_store(documents, settings)
    return store, False


def build_prompt(question: str, context: str, settings: dict[str, Any]) -> str:
    language = settings.get('language', 'en')
    template = settings.get('prompt_template', DEFAULT_SETTINGS['prompt_template'])
    return template.format(context=context, question=question, language=language)


def collect_context(question: str, settings: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    store, _ = load_or_build_vector_store(settings)
    docs_and_scores = store.similarity_search_with_score(question, k=settings['top_k'])
    context_parts: list[str] = []
    sources: list[dict[str, Any]] = []
    for document, _score in docs_and_scores:
        source = document.metadata.get('source', 'unknown')
        page = document.metadata.get('page', 'unknown')
        context_parts.append(document.page_content)
        sources.append({'source': source, 'page': page})
    return '\n\n'.join(context_parts), sources


def generate_answer(question: str, settings: dict[str, Any]) -> str:
    context, _sources = collect_context(question, settings)
    prompt = build_prompt(question, context, settings)
    payload = {
        'model': settings['llm_model'],
        'prompt': prompt,
        'stream': False,
        'options': {'temperature': settings['temperature']},
    }
    try:
        response = requests.post(f'{app.config["OLLAMA_BASE_URL"]}/api/generate', json=payload, timeout=600)
        response.raise_for_status()
        data = response.json()
        return data.get('response', '').strip() or 'No response was generated.'
    except Exception as exc:
        print(f'LLM generation failed: {exc}')
        return f'Sorry, I could not reach the local LLM backend. Please ensure Ollama is running and the model {settings["llm_model"]} is available. Error: {exc}'


def stream_answer(question: str, settings: dict[str, Any]):
    context, _sources = collect_context(question, settings)
    prompt = build_prompt(question, context, settings)
    payload = {
        'model': settings['llm_model'],
        'prompt': prompt,
        'stream': True,
        'options': {'temperature': settings['temperature']},
    }
    try:
        response = requests.post(f'{app.config["OLLAMA_BASE_URL"]}/api/generate', json=payload, stream=True, timeout=600)
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                payload_chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            text_chunk = payload_chunk.get('response', '')
            if text_chunk:
                yield text_chunk
    except Exception as exc:
        print(f'Streaming failed: {exc}')
        yield f'Sorry, I could not reach the local LLM backend. Please ensure Ollama is running and the model {settings["llm_model"]} is available. Error: {exc}'


@app.route('/')
def index() -> str:
    return render_template('upload.html', settings=get_user_settings(), files=list_uploaded_files())


@app.route('/upload', methods=['POST'])
def upload_documents():
    uploaded_files = request.files.getlist('files')
    if not uploaded_files or all(file.filename == '' for file in uploaded_files):
        return jsonify({'error': 'Please choose at least one PDF file.'}), 400

    upload_dir = get_upload_dir()
    saved_files: list[str] = []
    for uploaded_file in uploaded_files:
        if uploaded_file.filename == '':
            continue
        if not allowed_file(uploaded_file.filename):
            continue
        filename = secure_filename(uploaded_file.filename)
        uploaded_file.save(os.path.join(upload_dir, filename))
        saved_files.append(filename)

    if not saved_files:
        return jsonify({'error': 'No valid PDF files were uploaded.'}), 400

    return jsonify({'message': 'Files uploaded successfully.', 'files': saved_files})


@app.route('/delete/<path:filename>', methods=['POST'])
def delete_document(filename: str):
    file_path = os.path.join(get_upload_dir(), secure_filename(filename))
    if os.path.exists(file_path):
        os.remove(file_path)
    return redirect(url_for('index'))


@app.route('/build_rag', methods=['POST'])
def build_rag():
    settings = get_user_settings()
    upload_dir = get_upload_dir()
    try:
        documents = build_documents_from_pdfs(upload_dir)
        if not documents:
            return jsonify({'error': 'No text could be extracted from the uploaded PDFs.'}), 400
        create_vector_store(documents, settings)
        return jsonify({'message': 'RAG index built successfully.', 'documents': len(documents)})
    except Exception as exc:
        return jsonify({'error': f'Unable to build the RAG index: {exc}'}), 500


@app.route('/chat_page')
def chat_page() -> str:
    return render_template('chat.html', settings=get_user_settings(), history=load_chat_history())


@app.route('/chat', methods=['POST'])
def chat():
    payload = request.get_json(silent=True) or {}
    message = (payload.get('message') or request.form.get('message') or '').strip()
    if not message:
        return jsonify({'error': 'Please enter a question.'}), 400

    settings = get_user_settings()
    save_user_settings(settings)
    stream_enabled = bool(payload.get('stream') or request.args.get('stream'))

    if stream_enabled:
        def generate():
            answer_parts: list[str] = []
            for chunk in stream_answer(message, settings):
                answer_parts.append(chunk)
                yield chunk
            append_chat_message('user', message)
            append_chat_message('assistant', ''.join(answer_parts), sources=[])

        return Response(generate(), mimetype='text/plain; charset=utf-8')

    answer = generate_answer(message, settings)
    sources = []
    if answer and answer != 'No response was generated.':
        _, sources = collect_context(message, settings)
    append_chat_message('user', message)
    append_chat_message('assistant', answer, sources=sources)
    return jsonify({'answer': answer, 'sources': sources, 'history': load_chat_history()})


@app.route('/settings', methods=['POST'])
def update_settings():
    raw_settings = request.form.to_dict(flat=True)
    settings = get_user_settings()
    settings.update({
        'llm_model': raw_settings.get('llm_model', settings['llm_model']),
        'embedding_model': raw_settings.get('embedding_model', settings['embedding_model']),
        'chunk_size': int(raw_settings.get('chunk_size', settings['chunk_size'])),
        'chunk_overlap': int(raw_settings.get('chunk_overlap', settings['chunk_overlap'])),
        'top_k': int(raw_settings.get('top_k', settings['top_k'])),
        'temperature': float(raw_settings.get('temperature', settings['temperature'])),
        'language': raw_settings.get('language', settings['language']),
        'prompt_template': raw_settings.get('prompt_template', settings['prompt_template']),
    })
    save_user_settings(settings)
    return jsonify({'message': 'Settings updated.', 'settings': settings})


@app.route('/new_session', methods=['POST'])
def new_session():
    session_id = str(uuid.uuid4())
    session['session_id'] = session_id
    session['settings'] = dict(DEFAULT_SETTINGS)
    session['history'] = []
    session_root = get_session_root()
    if os.path.exists(session_root):
        shutil.rmtree(session_root)
    os.makedirs(session_root, exist_ok=True)
    return jsonify({'message': 'New session created.', 'session_id': session_id})


@app.route('/export_chat')
def export_chat():
    format_name = request.args.get('format', 'json').lower()
    history = load_chat_history()
    if format_name == 'txt':
        lines: list[str] = []
        for item in history:
            lines.append(f"{item['role'].upper()}: {item['content']}")
        content = '\n\n'.join(lines)
        response = Response(content, mimetype='text/plain; charset=utf-8')
        response.headers['Content-Disposition'] = 'attachment; filename=chat_history.txt'
        return response

    payload = {'session_id': get_session_id(), 'history': history}
    response = jsonify(payload)
    response.headers['Content-Disposition'] = 'attachment; filename=chat_history.json'
    return response


@app.route('/list_files')
def list_uploaded_files():
    upload_dir = get_upload_dir()
    if not os.path.exists(upload_dir):
        return []
    return [path for path in sorted(os.listdir(upload_dir)) if os.path.isfile(os.path.join(upload_dir, path))]


@app.route('/health')
def health() -> str:
    return jsonify({'status': 'ok', 'session_id': get_session_id()})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
