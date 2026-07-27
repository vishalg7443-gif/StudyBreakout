# StudyBreakout

StudyBreakout is an AI-powered, source-grounded retro escape-room game that turns your notes into four puzzle rooms with progressive hints, deterministic scoring, and a Mission Complete results screen.

## The Problem
Students often struggle to retain information from notes because learning is passive. Generic quiz generators can be ungrounded, inconsistent, and may reveal answers or drift away from the source material.

## The Solution
StudyBreakout uses Azure OpenAI and retrieval-augmented generation (RAG) to:
- extract and chunk user-provided text (PDF or TXT)
- embed chunks and retrieve relevant evidence per room
- generate grounded puzzle content with structured JSON
- validate and grade answers deterministically on the server
- provide progressive, source-grounded hints without exposing correct answers
- generate retro artwork asynchronously

## Target Users
- Students and educators using note-based study materials
- Learners who benefit from interactive, game-like reinforcement
- Teams that want grounded, auditable learning content

## Puzzle Types (4 Rooms)
1. **Multiple Choice** — choose the correct option.
2. **Evidence Selection** — select the single best evidence card.
3. **Matching** — drag/drop or dropdown matching pairs.
4. **Short Answer** — type a response; graded server-side.

## Progressive Source-Grounded Hints
Each room supports **three hint levels**:
- **Hint 1:** conceptual guidance (room-provided conceptual hint)
- **Hint 2:** a shortened exact excerpt from the top-ranked retrieved chunk
- **Hint 3:** an exact excerpt assembled from all referenced chunks (with overlap deduplication)

Hint penalties are applied deterministically (score decreases per newly unlocked hint level). The hint endpoint never returns correct answers.

## Learning Results and Analytics
After Room 4, the app shows a Mission Complete screen with:
- final score
- total time
- total wrong attempts
- total hints used
- rooms solved on the first attempt
- accuracy percentage
- collected key items

A Chart.js bar chart summarizes deterministic per-room performance using:
- wrong attempts
- hint levels used
- whether the room was solved on the first attempt

## Replay Using Existing Chunks and Embeddings
Replay supports two modes:
- **Play Again With New Puzzles:** reuses the already processed document, chunks, and embeddings to generate a new grounded game (new `run_id`).
- **Use Different Notes:** clears only the active session and returns to the home page.

## AI-Generated Retro Artwork
StudyBreakout generates a wide retro scene asynchronously using Azure OpenAI image generation. Artwork status is polled from the client, and gameplay is not blocked by artwork generation.

## How StudyBreakout Differs from a Generic Quiz Generator
- **Grounded content:** puzzles and hints are grounded in retrieved source chunks.
- **Progressive hints:** hints reveal excerpts progressively and never expose answers.
- **Deterministic grading:** server-side grading avoids client-side leakage.
- **Game structure:** four distinct puzzle mechanics with a retro UI.

## How StudyBreakout Differs from QuizCrawler
- **Escape-room flow:** a multi-room progression with locked-room rules.
- **Source-grounded hints:** progressive excerpts from retrieved chunks.
- **Artwork layer:** asynchronous retro scene generation.
- **Results analytics:** deterministic performance metrics and review prompts.

## Microsoft Technologies
- **GitHub**
- **GitHub Codespaces**
- **GitHub Copilot Agent mode**
- **Azure OpenAI** (chat model)
- **Azure OpenAI** (embeddings)
- **Azure OpenAI** (image generation)
- **Microsoft Foundry**

## Architecture Overview
- **Flask app (`app.py`)**
  - routes for processing, gameplay, hints, answers, artwork status, results, and replay
  - session state for score, progress, hint usage, and attempted submissions
- **Services layer**
  - `services/document_service.py`: PDF/TXT extraction and chunking
  - `services/rag_service.py`: embeddings + semantic retrieval
  - `services/game_service.py`: structured JSON generation + per-room validation
  - `services/azure_service.py`: Azure OpenAI chat/embeddings/image helpers

## PDF and Text Extraction
- Extract text from PDF/TXT
- Clean and normalize text
- Enforce minimum content length

## Chunking
- Split extracted text into overlapping chunks
- Store chunk IDs and chunk text for retrieval

## Embedding Generation
- Embed chunks in batches using Azure OpenAI embeddings
- Persist embeddings in the saved run

## Semantic Retrieval (RAG)
- Retrieve top relevant chunks per room topic using cosine similarity
- Provide retrieved chunks to the generator as grounded evidence

## Structured JSON Generation
- Generate strict JSON for each room
- Validate room schema and enforce required fields
- Apply per-room reliability rules and fallback generation when needed

## Python Validation and Fallback Generation
- Validate generated rooms and normalize schema
- If a room fails validation, retry up to a bounded number of attempts
- Use fallback only for the failing room, grounded in retrieved chunks

## Server-Side Grading and Answer Security
- Deterministic grading for multiple choice, evidence selection, and matching
- Short answer uses a grounded Azure fallback grader
- The hint endpoint never returns correct answers
- Correct answers are removed from the HTML payload before rendering

## Scoring System
- Start at 1000 points
- Wrong answers: deterministic penalty
- Hints: deterministic penalty per newly unlocked hint level

## Progressive Hint Penalties
- Hint 1 unlocks conceptual guidance
- Hint 2 unlocks a top chunk excerpt
- Hint 3 unlocks a combined excerpt
- Repeated hint requests do not deduct twice

## Deterministic Results Calculations
Results are computed in Python from:
- session totals (score, wrong attempts, hints used)
- per-room hint usage
- attempted submissions

No AI is used to invent results.

## Asynchronous Artwork Generation
- Artwork generation runs in a background thread
- Client polls `/api/art-status`
- Retry endpoint supports re-generation without blocking gameplay

## Setup

### Required Python Version
- Python 3.12+

### Environment Variables
Create `.env.example` by copying placeholders from the provided template.
Required variables (names only):
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_DEPLOYMENT`
- `AZURE_OPENAI_EMBEDDING_MODEL`
- `AZURE_OPENAI_TTS_MODEL`
- `AZURE_OPENAI_TRANSCRIBE_MODEL`
- `AZURE_OPENAI_IMAGE_MODEL`

### Install Dependencies
- `pip install -r requirements.txt`

### Run Locally
- Start the Flask app (see `Procfile` for the intended command).

## How to Use the Application
1. Upload a PDF or paste TXT notes.
2. Generate the escape room.
3. Play through Rooms 1–4.
4. Use progressive hints if needed.
5. View Mission Complete results.
6. Replay using existing chunks/embeddings or return with different notes.

## Demo Presentation Sequence
1. Show document processing and chunking.
2. Show grounded game generation per room.
3. Show progressive hints (Hint 1 → Hint 2 → Hint 3).
4. Show artwork generation status and non-blocking gameplay.
5. Finish Room 4 and display results analytics.
6. Demonstrate replay buttons.

## Demo Mode (When Live AI Is Unavailable)
If live Azure generation is temporarily unavailable, the app can fall back to **saved sample content**.

**Demo Mode - using saved sample content**
- The UI must clearly state that demo content is used.
- Demo Mode must not pretend live AI generation succeeded.
- Demo Mode must not include private uploaded documents.
- Demo Mode must not include API credentials.

## Responsible AI Limitations
- Generated content may contain errors.
- Hints are grounded in retrieved excerpts but still depend on the quality of the input notes.
- Short-answer grading uses a grounded Azure fallback grader.

## Privacy and Security Notes
- Uploaded documents are processed server-side.
- Correct answers are never exposed in normal HTML/JS.
- Artwork and run artifacts are stored under ignored directories.

## Future Improvements
- Stronger UI accessibility audits
- More robust overlap deduplication for Hint 3
- Additional analytics breakdowns

## Screenshot Placeholders
- [Add screenshot: Home page]
- [Add screenshot: Processing]
- [Add screenshot: Room UI]
- [Add screenshot: Hint levels]
- [Add screenshot: Mission Complete results]
- [Add screenshot: Replay]
