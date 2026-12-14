# GenAI Journey

Hands-on exercises covering LLM API calls, structured JSON output, embeddings, semantic/vector search, and chunking with ChromaDB.

## Prerequisites
- Python 3.13+
- A Google Gemini API key (for `API_Basics` and `Structured_JSON_output`)

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/satishyandamuri65/genai-journey.git
   cd genai-journey
   ```

2. **Create and activate a virtual environment**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   Copy `.env.example` to `.env` and add your Gemini API key:
   ```powershell
   Copy-Item .env.example .env   # macOS/Linux: cp .env.example .env
   ```
   Then edit `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```
   *(Optional: set `HF_TOKEN` in `.env` to avoid unauthenticated Hugging Face Hub download warnings.)*

## Running the Scripts

- **API Basics** (`gemini-2.5-flash`):
  ```bash
  python Week-1/API_Basics/first_call.py
  ```
- **Structured JSON Output** (`gemini-2.5-flash`):
  ```bash
  python Week-1/Structured_JSON_output/no_schema_demo.py
  python Week-1/Structured_JSON_output/skill_gap.py
  ```
- **Embeddings & Vector Search** (`sentence-transformers/all-MiniLM-L6-v2`, downloaded automatically on first run):
  ```bash
  python Week-1/Embeddings/sentence_transformer.py
  python Week-1/Embeddings/scematic_search.py
  python Week-1/Embeddings/vector_search.py
  ```
- **Chunking & ChromaDB** (indexes `Week-1/Chunking/data/` into a local `Week-1/Chunking/chroma_db/`):
  ```bash
  python Week-1/Chunking/chunk_search.py
  ```
