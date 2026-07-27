import os
import json
import pickle
import time
import uuid
import threading
from typing import Any

from flask import Flask, render_template, jsonify, request, session, redirect, url_for
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
from services.azure_service import AzureService
from services.document_service import DocumentService
from services.rag_service import RagService
from services.game_service import GameService
from services.azure_service import AzureService


def create_app() -> Flask:
    """Create and configure the Flask application."""
    # Load environment variables from .env (credentials are stored there).
    # IMPORTANT: Do not print or log secrets.
    load_dotenv()

    app = Flask(__name__)

    # Needed for Flask session.
    # For local dev only; in production use a strong secret.
    app.secret_key = os.getenv("FLASK_SECRET_KEY") or "dev-secret-key"

    # Track background generation threads to prevent duplicates.
    # Keyed by run_id.
    app.config["GEN_THREADS"] = {}

    # Background art generation threads keyed by run_id.
    app.config["ART_THREADS"] = {}

    def _validate_run_id(run_id: Any) -> str | None:
        """Validate run_id as UUID string.

        Returns normalized UUID string or None.
        """
        if run_id is None:
            return None
        try:
            # Normalize using uuid.UUID; accept UUID objects or strings.
            return str(uuid.UUID(str(run_id)))
        except Exception:
            return None

    def _safe_run_path(run_id: Any, filename_suffix: str) -> str | None:
        """Resolve a run file path safely within data/runs."""
        normalized = _validate_run_id(run_id)
        if not normalized:
            return None
        runs_dir = os.path.join(app.root_path, "data", "runs")
        resolved = os.path.abspath(os.path.join(runs_dir, f"{normalized}{filename_suffix}"))
        runs_dir_abs = os.path.abspath(runs_dir)
        if not (resolved == runs_dir_abs or resolved.startswith(runs_dir_abs + os.sep)):
            return None
        return resolved

    # Upload configuration
    app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, "uploads")
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10MB
    app.config["ALLOWED_EXTENSIONS"] = {".pdf", ".txt"}

    @app.get("/", endpoint="home")
    def home():
        # Beginner-friendly landing page.
        return render_template("index.html")

    def allowed_file(filename: str) -> bool:
        _, ext = os.path.splitext(filename.lower())
        return ext in app.config["ALLOWED_EXTENSIONS"]

    @app.post("/process")
    def process():
        """Validate user input and prepare for future processing.

        For now we only validate:
        - user supplied a file or pasted notes
        - only PDF/TXT are accepted
        - empty submissions show a friendly message
        - do not process embeddings yet
        """
        uploaded = request.files.get("document")
        pasted_notes = (request.form.get("pasted_notes") or "").strip()
        difficulty = (request.form.get("difficulty") or "").strip().lower()

        # Validate difficulty (basic)
        if difficulty not in {"easy", "medium", "hard"}:
            difficulty = "easy"

        has_file = uploaded is not None and uploaded.filename
        has_paste = bool(pasted_notes)

        if not has_file and not has_paste:
            return render_template(
                "index.html",
                error_message="Please upload a PDF/TXT file or paste your notes before generating your escape room.",
                selected_difficulty=difficulty,
            ), 400

        filename = None
        raw_bytes = None

        if has_file:
            filename = secure_filename(uploaded.filename)
            if not allowed_file(filename):
                return render_template(
                    "index.html",
                    error_message="Only PDF and TXT files are supported right now.",
                    selected_difficulty=difficulty,
                ), 400

            # Read bytes for extraction.
            raw_bytes = uploaded.read()

        # If pasted notes were provided, treat them as TXT content.
        if has_paste and not has_file:
            filename = "pasted_notes.txt"
            raw_bytes = pasted_notes.encode("utf-8")

        if raw_bytes is None:
            return render_template(
                "index.html",
                error_message="Please provide either a PDF/TXT file or pasted notes.",
                selected_difficulty=difficulty,
            ), 400

        # Extract + validate
        doc = DocumentService()
        try:
            extracted = doc.extract_text(filename, raw_bytes)
        except Exception as e:
            return render_template(
                "index.html",
                error_message=f"Could not read the document: {str(e)}",
                selected_difficulty=difficulty,
            ), 400

        extracted = doc.clean_text(extracted)
        if not extracted or len(extracted) < 250:
            return render_template(
                "index.html",
                error_message="Your material is empty or too short. Please provide at least 250 characters.",
                selected_difficulty=difficulty,
            ), 400

        # Chunking
        chunk_pairs = doc.chunk_text(extracted, chunk_size=800, overlap=100)
        if not chunk_pairs:
            return render_template(
                "index.html",
                error_message="No usable text chunks were found. Please try again.",
                selected_difficulty=difficulty,
            ), 400

        chunk_ids = [cid for cid, _ in chunk_pairs]
        chunks = [c for _, c in chunk_pairs]

        # Embeddings (batched)
        rag = RagService()
        embeddings = rag.embed_texts_in_batches(chunks, batch_size=16)
        embedding_dim = int(embeddings.shape[1]) if embeddings.ndim == 2 else 0

        # Unique run_id and persistence
        run_id = str(uuid.uuid4())
        created_at = time.time()
        word_count = len(extracted.split())

        run_data = {
            "original_text": extracted,
            "filename": filename,
            "chunks": [
                {"chunk_id": cid, "text": txt}
                for cid, txt in zip(chunk_ids, chunks)
            ],
            "embeddings": embeddings,
            "word_count": word_count,
            "difficulty": difficulty,
            "created_at": created_at,
        }

        os.makedirs(os.path.join(app.root_path, "data", "runs"), exist_ok=True)
        run_path = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
        with open(run_path, "wb") as f:
            pickle.dump(run_data, f)

        # Store only run_id in session.
        session["run_id"] = run_id

        return render_template(
            "processing.html",
            selected_difficulty=difficulty,
            message="Extraction, chunking, and embeddings are complete.",
            filename=filename,
            word_count=word_count,
            chunk_count=len(chunks),
            embedding_dim=embedding_dim,
            run_id=run_id,
        )

    def _load_run(run_id: str):
        run_path = _safe_run_path(run_id, ".pkl")
        if not run_path:
            raise ValueError("Invalid run_id.")
        try:
            with open(run_path, "rb") as f:
                return pickle.load(f)
        except FileNotFoundError:
            raise ValueError("Run not found.")

    @app.post("/api/search-notes")
    def api_search_notes():
        run_id = request.form.get("run_id") or session.get("run_id")
        query = (request.form.get("query") or "").strip()
        if not run_id:
            return jsonify({"error": "Missing run_id."}), 400
        if not query:
            return jsonify({"error": "Missing query."}), 400

        run_data = _load_run(run_id)
        chunks_struct = run_data["chunks"]
        chunks = [c["text"] for c in chunks_struct]
        embeddings = run_data["embeddings"]

        rag = RagService()
        results = rag.search_chunks(query, embeddings, chunks, top_k=3)
        # Return JSON for future UI; also render in processing.html.
        return render_template(
            "processing.html",
            selected_difficulty=run_data.get("difficulty"),
            message="Search complete.",
            filename=run_data.get("filename"),
            word_count=run_data.get("word_count"),
            chunk_count=len(chunks),
            embedding_dim=int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
            run_id=run_id,
            search_results=results,
        )

    @app.get("/game")
    def game():
        # Placeholder: game generation will use retrieved chunks.
        run_id = request.args.get("run_id") or session.get("run_id")
        run_id = _validate_run_id(run_id)
        if not run_id:
            return render_template("error.html", code=400, message="Missing run_id."), 400
        run_data = _load_run(run_id)
        # Never expose correct answers in normal page HTML/JS.
        game_obj = run_data.get("game")
        safe_game = game_obj
        if isinstance(game_obj, dict) and "rooms" in game_obj:
            safe_game = {**game_obj}
            safe_rooms = []
            for r in game_obj.get("rooms", []):
                if isinstance(r, dict):
                    r2 = {k: v for k, v in r.items() if k not in {"correct_answer", "acceptable_answers"}}
                    safe_rooms.append(r2)
                else:
                    safe_rooms.append(r)
            safe_game["rooms"] = safe_rooms

        # Ensure art status fields exist and kick off background generation.
        if "art_status" not in run_data:
            run_data["art_status"] = "processing" if run_data.get("game") else None
            run_data["art_error"] = None
            run_path = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
            with open(run_path, "wb") as f:
                pickle.dump(run_data, f)
        if isinstance(game_obj, dict) and "rooms" in game_obj:
            _ensure_art_thread(run_id, game_obj)
        return render_template("game.html", run_id=run_id, game=safe_game)

    def _compute_results(run_id: str) -> dict:
        run_data = _load_run(run_id)
        game = run_data.get("game") or {}
        rooms = game.get("rooms") or []

        # Session-derived totals.
        score = int(session.get("score", 1000))
        wrong_attempts = int(session.get("wrong_attempts", 0))
        hints_used = int(session.get("hints_used", 0))
        completed_rooms = int(session.get("completed_rooms", 0))
        collected_rewards = int(session.get("collected_rewards", 0))

        start_time = float(session.get("start_time", time.time()))
        total_time_s = max(0, int(time.time() - start_time))

        # Per-room stats from session.
        attempted = session.get("attempted_answers", {})
        hints_by_room = session.get("hints_by_room", {})

        rooms_solved_first_try = 0
        room_perf = []
        key_items = []

        # Key items: use room["reward"] if present and room was completed.
        for i, room in enumerate(rooms):
            room_key = str(i)
            used_levels = hints_by_room.get(room_key, [])
            used_levels_set = set(int(x) for x in used_levels)
            hint_levels_used = len(used_levels_set)

            # Count wrong attempts for this room by scanning attempted submissions.
            # We cannot expose correct answers; we only use deterministic grading results.
            # Since grading is deterministic, we can re-check each attempted answer.
            wrong_for_room = 0
            solved_first_try = False

            # Extract attempted answers for this room.
            # attempted keys are json dumps: {"room_index": X, "answer": Y}
            room_attempts = []
            for k in attempted.keys():
                try:
                    obj = json.loads(k)
                    if int(obj.get("room_index")) == i:
                        room_attempts.append(obj.get("answer"))
                except Exception:
                    continue

            # Determine correctness for each attempted answer.
            # First attempt correctness => solved_first_try.
            if room_attempts:
                first_correct = None
                for idx, ans in enumerate(room_attempts):
                    correct, _reason = _deterministic_check(room, ans)
                    if room.get("type") == "short_answer" and not correct:
                        grade = _azure_fallback_grade(room, ans, run_data)
                        correct = bool(grade.get("correct"))
                    if idx == 0:
                        first_correct = correct
                    if not correct:
                        wrong_for_room += 1
                solved_first_try = bool(first_correct)

            # If room was completed but no attempts recorded, treat as not first-try.
            if solved_first_try:
                rooms_solved_first_try += 1

            reward = room.get("reward")
            if reward and (i < completed_rooms):
                key_items.append(reward)

            room_perf.append({
                "room_index": i,
                "wrong_attempts": wrong_for_room,
                "hint_levels_used": hint_levels_used,
                "solved_first_try": solved_first_try,
                "topic": room.get("topic"),
                "explanation": room.get("explanation"),
            })

        total_rooms = len(rooms) if isinstance(rooms, list) else 0
        accuracy_pct = 0
        if total_rooms > 0:
            accuracy_pct = int(round((rooms_solved_first_try / total_rooms) * 100))

        return {
            "run_id": run_id,
            "final_score": score,
            "total_time_s": total_time_s,
            "total_wrong_attempts": wrong_attempts,
            "total_hints_used": hints_used,
            "rooms_solved_first_try": rooms_solved_first_try,
            "accuracy_pct": accuracy_pct,
            "collected_key_items": key_items,
            "room_perf": room_perf,
            "completed_rooms": completed_rooms,
            "collected_rewards": collected_rewards,
        }

    @app.get("/results")
    def results():
        run_id = _validate_run_id(session.get("run_id"))
        if not run_id:
            return redirect(url_for("home"))

        # Prevent double calculation/recording.
        if session.get("results_computed"):
            results_data = session.get("results_data")
            if results_data:
                return render_template("results.html", results=results_data)

        results_data = _compute_results(run_id)
        session["results_data"] = results_data
        session["results_computed"] = True
        return render_template("results.html", results=results_data)

    @app.post("/api/replay-new")
    def api_replay_new():
        # Reuse the existing processed document/run chunks/embeddings.
        # We generate a new game (new run_id) but do not re-upload/re-embed.
        payload = request.json if request.is_json else {}
        base_run_id = _validate_run_id(payload.get("base_run_id") or session.get("run_id"))
        if not base_run_id:
            return jsonify({"error": "Missing base_run_id."}), 400

        base_run = _load_run(base_run_id)
        # Generate new game using existing chunks/embeddings.
        game_service = GameService()
        new_run_id = str(uuid.uuid4())
        new_run = dict(base_run)
        new_run["created_at"] = time.time()
        new_run["run_id"] = new_run_id

        # Generate new game content (grounded) using existing chunks/embeddings.
        new_game = game_service.generate_game(new_run)
        new_run["game"] = new_game

        os.makedirs(os.path.join(app.root_path, "data", "runs"), exist_ok=True)
        run_path = os.path.join(app.root_path, "data", "runs", f"{new_run_id}.pkl")
        with open(run_path, "wb") as f:
            pickle.dump(new_run, f)

        # Preserve original saved run by switching only session.
        session["run_id"] = new_run_id
        session["results_computed"] = False
        session["results_data"] = None
        session["current_room"] = 0
        session["score"] = 1000
        session["wrong_attempts"] = 0
        session["hints_used"] = 0
        session["completed_rooms"] = 0
        session["collected_rewards"] = 0
        session["start_time"] = time.time()
        session["hints_by_room"] = {}
        session["attempted_answers"] = {}

        return jsonify({"ok": True, "run_id": new_run_id})

    @app.post("/api/replay-different-notes")
    def api_replay_different_notes():
        # Clear only the active session and return home.
        session.clear()
        return jsonify({"ok": True})

    def _ensure_art_thread(run_id: str, game_obj: dict) -> None:
        # Start background image generation if not already started.
        if run_id in app.config["ART_THREADS"]:
            return

        # If art_status already exists, don't regenerate.
        if isinstance(game_obj, dict) and game_obj.get("art_status") in {"processing", "complete"}:
            return

        def worker():
            try:
                # Mark processing
                run_data = _load_run(run_id)
                run_data["art_status"] = "processing"
                run_data["art_error"] = None
                # Persist immediately
                run_path = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
                with open(run_path, "wb") as f:
                    pickle.dump(run_data, f)

                azure = AzureService()
                title = (game_obj.get("game_title") or "")
                subject = (game_obj.get("subject") or "")
                prompt = (
                    "16-bit pixel-art educational escape room, retro science laboratory, "
                    "glowing monitors, locked doors, clue terminals, neon teal and amber lighting, "
                    "cinematic side-view game environment, mysterious but student-friendly, "
                    "no people, no letters, no logos, no readable text, wide composition. "
                    f"Game title: {title}. Subject: {subject}. "
                    "Retro Laboratory theme."
                )

                # Generate image (non-blocking for gameplay)
                # Azure image API shape varies; handle common response formats.
                resp = azure._get_client().images.generate(
                    model=azure.image_model,
                    prompt=prompt,
                    size="1536x1024",
                )

                # Extract base64 or URL
                b64 = None
                if hasattr(resp, "data") and resp.data:
                    item = resp.data[0]
                    if hasattr(item, "b64_json"):
                        b64 = item.b64_json
                    elif hasattr(item, "url"):
                        # If URL returned, we can't fetch without extra logic; treat as error.
                        b64 = None

                if not b64:
                    raise RuntimeError("Azure image response missing b64_json")

                import base64
                img_bytes = base64.b64decode(b64)

                out_dir = os.path.join(app.root_path, "static", "generated")
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"{run_id}.png")
                with open(out_path, "wb") as f:
                    f.write(img_bytes)

                run_data = _load_run(run_id)
                run_data["art_status"] = "complete"
                run_data["art_path"] = f"/static/generated/{run_id}.png"
                run_path = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
                with open(run_path, "wb") as f:
                    pickle.dump(run_data, f)
            except Exception as e:
                try:
                    run_data = _load_run(run_id)
                    run_data["art_status"] = "error"
                    run_data["art_error"] = str(e)
                    run_path = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
                    with open(run_path, "wb") as f:
                        pickle.dump(run_data, f)
                except Exception:
                    pass
            finally:
                app.config["ART_THREADS"].pop(run_id, None)

        t = threading.Thread(target=worker, daemon=True)
        app.config["ART_THREADS"][run_id] = t
        t.start()

    @app.get("/api/art-status")
    def api_art_status():
        run_id = _validate_run_id(request.args.get("run_id") or session.get("run_id"))
        if not run_id:
            return jsonify({"error": "Missing run_id."}), 400
        try:
            run_data = _load_run(run_id)
        except ValueError:
            return jsonify({"error": "Run not found."}), 404
        except FileNotFoundError:
            # Defensive: ensure missing run artifacts never produce 500.
            return jsonify({"error": "Run not found."}), 404
        return jsonify({
            "art_status": run_data.get("art_status"),
            "art_path": run_data.get("art_path"),
            "art_error": run_data.get("art_error"),
        })

    @app.post("/api/retry-art")
    def api_retry_art():
        payload = request.json if request.is_json else {}
        run_id = _validate_run_id(payload.get("run_id") or session.get("run_id"))
        if not run_id:
            return jsonify({"error": "Missing run_id."}), 400

        # Prevent duplicate threads for the same run.
        if run_id in app.config["ART_THREADS"]:
            return jsonify({"ok": True, "art_status": "processing"})

        # Set status to processing and clear previous error.
        try:
            run_data = _load_run(run_id)
        except ValueError:
            return jsonify({"error": "Run not found."}), 404
        run_data["art_status"] = "processing"
        run_data["art_error"] = None
        run_data.pop("art_path", None)
        run_path = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
        with open(run_path, "wb") as f:
            pickle.dump(run_data, f)

        game_obj = run_data.get("game")
        if not isinstance(game_obj, dict):
            return jsonify({"error": "Game not generated yet."}), 400

        # Start generation in background.
        def worker_wrapper():
            try:
                # Reuse the same logic by calling the internal ensure function.
                # It will see ART_THREADS empty and start a new worker.
                pass
            finally:
                app.config["ART_THREADS"].pop(run_id, None)

        # Start a new thread that calls the same worker logic as _ensure_art_thread.
        # We implement it inline to avoid changing gameplay logic.
        def worker():
            try:
                run_data_local = _load_run(run_id)
                run_data_local["art_status"] = "processing"
                run_data_local["art_error"] = None
                run_path_local = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
                with open(run_path_local, "wb") as f:
                    pickle.dump(run_data_local, f)

                azure = AzureService()
                title = (game_obj.get("game_title") or "")
                subject = (game_obj.get("subject") or "")
                prompt = (
                    "16-bit pixel-art educational escape room, retro science laboratory, "
                    "glowing monitors, locked doors, clue terminals, neon teal and amber lighting, "
                    "cinematic side-view game environment, mysterious but student-friendly, "
                    "no people, no letters, no logos, no readable text, wide composition. "
                    f"Game title: {title}. Subject: {subject}. "
                    "Retro Laboratory theme."
                )

                resp = azure._get_client().images.generate(
                    model=azure.image_model,
                    prompt=prompt,
                    size="1536x1024",
                )

                b64 = None
                if hasattr(resp, "data") and resp.data:
                    item = resp.data[0]
                    if hasattr(item, "b64_json"):
                        b64 = item.b64_json
                    elif hasattr(item, "url"):
                        b64 = None
                if not b64:
                    raise RuntimeError("Azure image response missing b64_json")

                import base64
                img_bytes = base64.b64decode(b64)

                out_dir = os.path.join(app.root_path, "static", "generated")
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, f"{run_id}.png")
                with open(out_path, "wb") as f:
                    f.write(img_bytes)

                run_data_local = _load_run(run_id)
                run_data_local["art_status"] = "complete"
                run_data_local["art_path"] = f"/static/generated/{run_id}.png"
                run_data_local["art_error"] = None
                run_path_local = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
                with open(run_path_local, "wb") as f:
                    pickle.dump(run_data_local, f)
            except Exception as e:
                try:
                    run_data_local = _load_run(run_id)
                    run_data_local["art_status"] = "error"
                    run_data_local["art_error"] = str(e)
                    run_path_local = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
                    with open(run_path_local, "wb") as f:
                        pickle.dump(run_data_local, f)
                except Exception:
                    pass
            finally:
                app.config["ART_THREADS"].pop(run_id, None)

        t = threading.Thread(target=worker, daemon=True)
        app.config["ART_THREADS"][run_id] = t
        t.start()

        return jsonify({"ok": True, "art_status": "processing"})

    def _ensure_game_session(run_id: str):
        # Initialize session values if missing.
        now = time.time()
        if session.get("run_id") != run_id:
            # Do not reset progress on refresh for the same run.
            session["run_id"] = run_id
        if "score" not in session:
            session["score"] = 1000
        if "wrong_attempts" not in session:
            session["wrong_attempts"] = 0
        if "hints_used" not in session:
            session["hints_used"] = 0
        if "completed_rooms" not in session:
            session["completed_rooms"] = 0
        if "collected_rewards" not in session:
            session["collected_rewards"] = 0
        if "current_room" not in session:
            session["current_room"] = 0
        if "start_time" not in session:
            session["start_time"] = now
        if "hints_by_room" not in session:
            session["hints_by_room"] = {}
        if "attempted_answers" not in session:
            session["attempted_answers"] = {}

    def _load_run_for_game(run_id: str):
        run_data = _load_run(run_id)
        if "game" not in run_data or not isinstance(run_data["game"], dict):
            raise ValueError("Game not generated yet.")
        return run_data

    @app.post("/api/gamestate")
    def api_gamestate():
        run_id = _validate_run_id(request.json.get("run_id") if request.is_json else None)
        if not run_id:
            return jsonify({"error": "Missing run_id."}), 400
        try:
            _ensure_game_session(run_id)
            return jsonify({
                "current_room": session.get("current_room", 0),
                "score": session.get("score", 1000),
                "wrong_attempts": session.get("wrong_attempts", 0),
                "hints_used": session.get("hints_used", 0),
                "completed_rooms": session.get("completed_rooms", 0),
                "collected_rewards": session.get("collected_rewards", 0),
                "start_time_ms": int(session.get("start_time", time.time()) * 1000),
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    def _normalize_short_answer(s: str) -> str:
        # Requirements:
        # - lowercase
        # - trim spaces
        # - remove basic punctuation
        # - collapse repeated spaces
        import re

        s = (s or "").lower().strip()
        # Remove basic punctuation (keep alphanumerics and spaces).
        s = re.sub(r"[^a-z0-9\s]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def _deterministic_check(room: dict, answer: Any) -> tuple[bool, str]:
        rtype = room.get("type")
        if rtype == "multiple_choice":
            acceptable = room.get("acceptable_answers") or []
            if answer in acceptable:
                return True, "Correct choice."
            return False, "Wrong choice."
        if rtype == "evidence_selection":
            # New schema: player selects exactly ONE evidence statement.
            evidence_statements = room.get("evidence_statements") or []
            correct_answer = room.get("correct_answer")
            acceptable = room.get("acceptable_answers") or []

            if not isinstance(evidence_statements, list) or len(evidence_statements) != 3:
                return False, "Evidence set does not match."
            if not isinstance(correct_answer, str) or not correct_answer.strip():
                return False, "Evidence set does not match."
            if not isinstance(acceptable, list) or len(acceptable) != 1:
                return False, "Evidence set does not match."
            if not isinstance(answer, str):
                return False, "Evidence set does not match."

            selected = answer.strip()
            ca = correct_answer.strip()
            if selected != ca:
                return False, "Evidence set does not match."
            if selected not in evidence_statements:
                return False, "Evidence set does not match."
            if acceptable[0].strip() != ca:
                return False, "Evidence set does not match."
            return True, "Correct evidence."
        if rtype == "matching":
            # answer is list of right indices aligned to left order.
            acceptable = room.get("acceptable_answers")
            if not isinstance(acceptable, list) or not isinstance(answer, list):
                return False, "Matching is incorrect."
            if len(answer) != len(acceptable):
                return False, "Matching is incorrect."
            # Validate exact pairs deterministically.
            # acceptable_answers is expected to be a list of right indices.
            if answer == acceptable:
                return True, "Correct matching."
            return False, "Matching is incorrect."
        if rtype == "short_answer":
            acceptable = room.get("acceptable_answers") or []
            norm = _normalize_short_answer(answer if isinstance(answer, str) else "")
            for a in acceptable:
                if _normalize_short_answer(a) == norm:
                    return True, "Correct short answer."
            return False, "Short answer does not match."
        return False, "Unknown room type."

    def _azure_fallback_grade(room: dict, answer: Any, run_data: dict) -> dict:
        # Only used for short_answer.
        # Must return validated JSON: {"correct": bool, "reason": "..."}
        # Requirements:
        # - Give grader: user answer, acceptable answers, exact supporting source excerpt
        # - Require JSON: {"correct": true/false, "reason": "..."}
        # - Validate grader response; default incorrect if malformed.
        acceptable = room.get("acceptable_answers") or []
        user_answer = answer if isinstance(answer, str) else ""

        # Use the actual retrieved chunk text from run_data['chunks'].
        # Requirements: do NOT substitute chunk ids for text.
        source_excerpt = ""
        try:
            src_ids = room.get("source_chunk_ids") or []
            if isinstance(src_ids, list) and src_ids:
                chunks_struct = run_data.get("chunks") or []
                id_to_text = {}
                for c in chunks_struct:
                    if isinstance(c, dict) and "chunk_id" in c and "text" in c:
                        id_to_text[str(c["chunk_id"])] = c["text"]
                # Build excerpt from the first few chunks.
                parts = []
                for cid in src_ids[:3]:
                    txt = id_to_text.get(str(cid))
                    if txt:
                        parts.append(txt)
                source_excerpt = "\n\n".join(parts).strip()
        except Exception:
            source_excerpt = ""

        prompt = (
            "You are grading a short-answer response for an escape-room. "
            "Return valid JSON only with keys: correct (boolean) and reason (string). "
            "Do not include markdown. "
            "Use the supporting source excerpt to judge correctness."
        )
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps({
                    "user_answer": user_answer,
                    "acceptable_answers": acceptable,
                    "supporting_source_excerpt": source_excerpt,
                }),
            },
        ]

        resp = GameService().azure.create_chat_completion(messages, response_format={"type": "json_object"})
        content = resp.choices[0].message.content
        try:
            data = json.loads(content)
            if (
                isinstance(data, dict)
                and isinstance(data.get("correct"), bool)
                and isinstance(data.get("reason"), str)
            ):
                return {"correct": data["correct"], "reason": data["reason"]}
        except Exception:
            pass
        return {"correct": False, "reason": "Malformed grading response; defaulting to incorrect."}

    @app.post("/api/answer")
    def api_answer():
        if not request.is_json:
            return jsonify({"error": "Expected JSON."}), 400
        payload = request.json
        run_id = _validate_run_id(payload.get("run_id"))
        room_index = payload.get("room_index")
        answer = payload.get("answer")
        if not run_id or room_index is None:
            return jsonify({"error": "Missing run_id or room_index."}), 400

        try:
            _ensure_game_session(run_id)
            run_data = _load_run_for_game(run_id)
            game = run_data["game"]
            rooms = game.get("rooms", [])
            if not isinstance(rooms, list) or room_index < 0 or room_index >= len(rooms):
                return jsonify({"error": "Invalid room index."}), 400

            # Prevent skipping rooms.
            if int(room_index) != int(session.get("current_room", 0)):
                return jsonify({"error": "Room is locked."}), 403

            room = rooms[int(room_index)]
            attempted = session.get("attempted_answers", {})
            key = json.dumps({"room_index": room_index, "answer": answer}, sort_keys=True)
            if attempted.get(key):
                return jsonify({"error": "Duplicate submission."}), 409
            attempted[key] = True
            session["attempted_answers"] = attempted

            correct, reason = _deterministic_check(room, answer)
            # Only short_answer uses Azure fallback grading.
            if room.get("type") == "short_answer" and not correct:
                grade = _azure_fallback_grade(room, answer, run_data)
                correct = bool(grade.get("correct"))
                reason = grade.get("reason")

            score = int(session.get("score", 1000))
            wrong_attempts = int(session.get("wrong_attempts", 0))
            completed_rooms = int(session.get("completed_rooms", 0))
            collected_rewards = int(session.get("collected_rewards", 0))

            if correct:
                # Reward collection (simple: count rewards)
                reward = room.get("reward")
                if reward:
                    collected_rewards += 1
                completed_rooms += 1
                next_room = int(session.get("current_room", 0)) + 1
                session["current_room"] = next_room
                session["completed_rooms"] = completed_rooms
                session["collected_rewards"] = collected_rewards
                session["score"] = score
                game_completed = next_room >= len(rooms)
                return jsonify({
                    "correct": True,
                    "reason": reason,
                    "score": score,
                    "wrong_attempts": wrong_attempts,
                    "completed_rooms": completed_rooms,
                    "next_room_index": next_room,
                    "collected_rewards": collected_rewards,
                    "game_completed": game_completed,
                })
            else:
                score = max(0, score - 75)
                wrong_attempts += 1
                session["score"] = score
                session["wrong_attempts"] = wrong_attempts
                return jsonify({
                    "correct": False,
                    "reason": reason,
                    "score": score,
                    "wrong_attempts": wrong_attempts,
                    "completed_rooms": completed_rooms,
                    "next_room_index": int(session.get("current_room", 0)),
                    "collected_rewards": collected_rewards,
                    "game_completed": False,
                })
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/api/hint")
    def api_hint():
        if not request.is_json:
            return jsonify({"error": "Expected JSON."}), 400
        payload = request.json
        run_id = _validate_run_id(payload.get("run_id"))
        room_index = payload.get("room_index")
        requested_level = payload.get("level")
        if not run_id or room_index is None:
            return jsonify({"error": "Missing run_id or room_index."}), 400

        try:
            _ensure_game_session(run_id)
            run_data = _load_run_for_game(run_id)
            rooms = run_data["game"].get("rooms", [])
            if int(room_index) != int(session.get("current_room", 0)):
                return jsonify({"error": "Room is locked."}), 403
            room = rooms[int(room_index)]

            hints_by_room = session.get("hints_by_room", {})
            room_key = str(room_index)
            used_levels = hints_by_room.get(room_key, [])

            # Determine next hint level to unlock.
            # - If client requests a specific level, only allow it if it is the next sequential level.
            # - Otherwise, unlock the next sequential level.
            used_set = set(int(x) for x in used_levels)
            next_level = 1
            while next_level in used_set and next_level < 3:
                next_level += 1
            if next_level > 3:
                return jsonify({
                    "hint": "All hints already used for this room.",
                    "score": int(session.get("score", 1000)),
                    "hints_used": int(session.get("hints_used", 0)),
                    "level": 3,
                })

            if requested_level is not None:
                try:
                    requested_level = int(requested_level)
                except Exception:
                    requested_level = None
                if requested_level not in (1, 2, 3):
                    return jsonify({"error": "Invalid hint level."}), 400
                if requested_level != next_level:
                    return jsonify({
                        "hint": "Hint level is locked.",
                        "score": int(session.get("score", 1000)),
                        "hints_used": int(session.get("hints_used", 0)),
                        "level": next_level,
                    }), 403
                level = requested_level
            else:
                level = next_level

            # Cost for new hint level.
            score = max(0, int(session.get("score", 1000)) - 50)
            session["score"] = score
            session["hints_used"] = int(session.get("hints_used", 0)) + 1
            used_levels.append(level)
            hints_by_room[room_key] = used_levels
            session["hints_by_room"] = hints_by_room

            # Hint 1: conceptual hint (existing behavior).
            if level == 1:
                hint_text = room.get("conceptual_hint") or room.get("hint") or "No hint available."
                return jsonify({
                    "hint": hint_text,
                    "score": score,
                    "hints_used": int(session.get("hints_used", 0)),
                    "level": 1,
                })

            # Hint 2/3: source-grounded exact excerpts from stored chunks.
            run_chunks = run_data.get("chunks") or {}
            source_chunk_ids = room.get("source_chunk_ids") or []

            # Normalize chunk ids to strings for lookup.
            source_chunk_ids_norm = []
            for cid in source_chunk_ids:
                if cid is None:
                    continue
                source_chunk_ids_norm.append(str(cid))

            def _get_chunk_text(chunk_id_str: str) -> str | None:
                chunk = run_chunks.get(chunk_id_str)
                if not chunk:
                    return None
                # chunk may be stored as dict with text/content, or as raw string.
                if isinstance(chunk, str):
                    return chunk
                if isinstance(chunk, dict):
                    for k in ("text", "content", "chunk", "chunk_text"):
                        if k in chunk and isinstance(chunk[k], str) and chunk[k].strip():
                            return chunk[k]
                return None

            # Hint 2: only first/highest-ranked chunk from source_chunk_ids.
            if level == 2:
                first_id = source_chunk_ids_norm[0] if source_chunk_ids_norm else None
                if not first_id:
                    return jsonify({
                        "hint": "Source excerpt is unavailable.",
                        "score": score,
                        "hints_used": int(session.get("hints_used", 0)),
                        "level": 2,
                    })
                text = _get_chunk_text(first_id)
                if not text:
                    return jsonify({
                        "hint": "Source excerpt is unavailable.",
                        "score": score,
                        "hints_used": int(session.get("hints_used", 0)),
                        "level": 2,
                    })

                # Cap displayed length.
                cap_chars = 900
                hint_text = text[:cap_chars]
                return jsonify({
                    "hint": hint_text,
                    "score": score,
                    "hints_used": int(session.get("hints_used", 0)),
                    "level": 2,
                })

            # Hint 3: all valid chunks referenced by source_chunk_ids, in existing order.
            # Remove duplicate overlapping text when possible.
            if level == 3:
                texts_in_order = []
                for cid_str in source_chunk_ids_norm:
                    t = _get_chunk_text(cid_str)
                    if t and t.strip():
                        texts_in_order.append(t)

                if not texts_in_order:
                    return jsonify({
                        "hint": "Source excerpt is unavailable.",
                        "score": score,
                        "hints_used": int(session.get("hints_used", 0)),
                        "level": 3,
                    })

                # Deduplicate by suffix/prefix overlap.
                def _dedupe_overlap(prev: str, nxt: str) -> str:
                    prev_s = prev.rstrip()
                    nxt_s = nxt.lstrip()
                    if not prev_s or not nxt_s:
                        return prev + nxt
                    # Try overlaps up to 200 chars.
                    max_olap = min(200, len(prev_s), len(nxt_s))
                    for ol in range(max_olap, 20, -1):
                        if prev_s[-ol:] == nxt_s[:ol]:
                            return prev_s + "\n" + nxt_s[ol:]
                    return prev_s + "\n" + nxt_s

                combined = texts_in_order[0]
                for t in texts_in_order[1:]:
                    combined = _dedupe_overlap(combined, t)

                # Cap displayed length.
                cap_chars = 2200
                hint_text = combined[:cap_chars]
                return jsonify({
                    "hint": hint_text,
                    "score": score,
                    "hints_used": int(session.get("hints_used", 0)),
                    "level": 3,
                })

            return jsonify({
                "error": "Invalid hint level.",
            }), 400
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/restart-game")
    def restart_game():
        if not request.is_json:
            return jsonify({"error": "Expected JSON."}), 400
        payload = request.json
        run_id = _validate_run_id(payload.get("run_id"))
        if not run_id:
            return jsonify({"error": "Missing run_id."}), 400
        try:
            # Reset progress but keep run file intact.
            session["run_id"] = run_id
            session["current_room"] = 0
            session["score"] = 1000
            session["wrong_attempts"] = 0
            session["hints_used"] = 0
            session["completed_rooms"] = 0
            session["collected_rewards"] = 0
            session["start_time"] = time.time()
            session["hints_by_room"] = {}
            session["attempted_answers"] = {}
            return jsonify({"ok": True})
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/generate-game")
    def generate_game():
        # Prefer session run_id; fall back to form.
        run_id = _validate_run_id(session.get("run_id") or request.form.get("run_id"))
        if not run_id:
            # Friendly redirect back home.
            return redirect(url_for("home"))

        # Mark generation as processing and start in background.
        run_data = _load_run(run_id)
        run_data["generation_status"] = "processing"
        run_data["generation_error"] = None
        run_path = _safe_run_path(run_id, ".pkl")
        if not run_path:
            return redirect(url_for("home"))
        with open(run_path, "wb") as f:
            pickle.dump(run_data, f)

        # Prevent multiple generation threads for the same run.
        threads = app.config["GEN_THREADS"]
        if run_id not in threads or not threads[run_id].is_alive():
            t = threading.Thread(
                target=_background_generate_game,
                args=(app.root_path, run_id),
                daemon=False,
            )
            threads[run_id] = t
            t.start()

        # Initialize gameplay session values (foundation).
        session["game_run_id"] = run_id
        session["room_index"] = 0

        # Redirect to generating page immediately.
        return redirect(url_for("generating", run_id=run_id))

    def _background_generate_game(root_path: str, run_id: str):
        """Background worker to generate and validate the game.

        Must not use Flask request/session context.
        """
        try:
            # run_id is validated at request entry; still guard here.
            normalized = _validate_run_id(run_id)
            if not normalized:
                return
            run_path = os.path.join(root_path, "data", "runs", f"{normalized}.pkl")
            with open(run_path, "rb") as f:
                run_data = pickle.load(f)

            game_service = GameService()
            game = game_service.generate_game(run_data)

            run_data["game"] = game
            run_data["generation_status"] = "complete"
            run_data["generation_error"] = None

            with open(run_path, "wb") as f:
                pickle.dump(run_data, f)
        except Exception as e:
            # Log technical errors to terminal.
            # Avoid logging run_id or sensitive details.
            app.logger.warning("[generate-game background] run generation failed.")
            # Store only safe error message.
            try:
                normalized = _validate_run_id(run_id)
                if not normalized:
                    return
                run_path = os.path.join(root_path, "data", "runs", f"{normalized}.pkl")
                with open(run_path, "rb") as f:
                    run_data = pickle.load(f)
                run_data["generation_status"] = "error"
                run_data["generation_error"] = "Game generation failed. Please try again."
                with open(run_path, "wb") as f:
                    pickle.dump(run_data, f)
            except Exception:
                pass

    @app.get("/generating")
    def generating():
        run_id = _validate_run_id(request.args.get("run_id") or session.get("run_id"))
        if not run_id:
            return redirect(url_for("home"))
        return render_template("generating.html", run_id=run_id)

    @app.get("/api/generation-status")
    def api_generation_status():
        run_id = _validate_run_id(request.args.get("run_id") or session.get("run_id"))
        if not run_id:
            return jsonify({"status": "error", "error": "Missing run_id."}), 400
        try:
            run_data = _load_run(run_id)
            status = run_data.get("generation_status") or "processing"
            err = run_data.get("generation_error")
            return jsonify({"status": status, "error": err})
        except Exception:
            return jsonify({"status": "error", "error": "Could not load generation status."}), 500

    @app.get("/health")
    def health():
        # Return a minimal JSON payload without exposing credentials.
        azure = AzureService()
        env_present = azure.credentials_present()

        # Safe connection checks (no secrets in response).
        chat_status = {"ok": False}
        embed_status = {"ok": False}
        if env_present:
            chat_status = azure.test_chat_connection()
            embed_status = azure.test_embedding_connection()

        return jsonify({
            "status": "ok",
            "app": "StudyBreakout",
            "azure": {
                "credentials_present": env_present,
                "chat": {"ok": chat_status.get("ok", False)},
                "embeddings": {"ok": embed_status.get("ok", False)},
            },
        })

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("error.html", code=404, message="Page not found."), 404

    @app.errorhandler(500)
    def internal_error(_err):
        return render_template("error.html", code=500, message="Something went wrong."), 500

    return app


app = create_app()


if __name__ == "__main__":
    # Run on port 5000 with debug=True (per your requirement).
    app.run(host="0.0.0.0", port=5000, debug=True)
