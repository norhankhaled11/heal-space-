# heal-space-
AI-powered VR psychotherapy system using Agentic AI, RAG, LLMs, and personalized virtual avatars to support therapist-supervised psychodrama sessions.

## Run the project locally

The application runs its RAG retrieval and response generation locally. It uses
[Ollama](https://ollama.com/) with `gemma3:4b` by default, so no cloud API key is
required.

### Prerequisites

- Python 3.11 or 3.12
- Ollama
- Git (optional, if you already have the project files)

When installing Python on Windows, select **Add Python to PATH**. You can verify
the installations from PowerShell:

```powershell
python --version
ollama --version
```

### 1. Open the project directory

```powershell
cd D:\heal-space-
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow it for the current terminal
session and try again:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install the Python dependencies

```powershell
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

### 4. Download and start the local model

Download Gemma once:

```powershell
ollama pull gemma3:4b
```

Make sure Ollama is running:

```powershell
ollama serve
```

If Ollama reports that port `11434` is already in use, the Ollama service is
already running and you can continue.

### 5. Start the application

Keep Ollama running. Open another PowerShell terminal and run:

```powershell
cd D:\heal-space-
.\.venv\Scripts\Activate.ps1
python backend\app.py
```

Open <http://localhost:5000> in your browser.

The first request can take longer because the local embedding model must load.

### Optional configuration

The defaults are listed in `.env.example`. To change the Ollama server, model,
or response timeout, copy it to `.env` and edit the values:

```powershell
Copy-Item .env.example .env
```

Available settings:

```dotenv
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=gemma3:4b
OLLAMA_TIMEOUT=180
```
