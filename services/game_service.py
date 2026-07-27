from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

from services.azure_service import AzureService
from services.rag_service import RagService


class GameService:
    """Generate a grounded escape-room game from uploaded material."""

    ROOM_TYPES = {
        "multiple_choice",
        "evidence_selection",
        "matching",
        "short_answer",
    }

    ROOM_IDS = {
        "multiple_choice",
        "evidence_selection",
        "matching",
        "short_answer",
    }

    def __init__(self, azure: AzureService | None = None, rag: RagService | None = None):
        self.azure = azure or AzureService()
        self.rag = rag or RagService(self.azure)

    def _fallback_game(self) -> Dict[str, Any]:
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fallback_game.json")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_room_fallback_from_retrieval(
        self,
        room_type: str,
        topic: str,
        room_chunks: List[Tuple[str, str]],
        difficulty: str,
    ) -> Dict[str, Any]:
        # Build a grounded fallback room using the retrieved chunks.
        chunk_ids = [cid for cid, _ in room_chunks]
        chunk_texts = "\n\n".join([f"[{cid}] {txt[:1500]}" for cid, txt in room_chunks])

        # Use the same schema as normal generation.
        room_schema = {
            "id": room_type,
            "type": room_type,
            "title": "...",
            "story": "...",
            "topic": topic,
            "question": "...",
            "choices": ["...", "...", "...", "..."],
            "evidence_statements": ["...", "...", "..."],
            "matching_pairs": [["...","..."],["...","..."],["...","..."],["...","..."]],
            "correct_answer": "...",
            "acceptable_answers": ["..."],
            "explanation": "...",
            "conceptual_hint": "...",
            "reward": "...",
            "source_chunk_ids": chunk_ids,
        }
        if room_type == "multiple_choice":
            room_schema.pop("evidence_statements")
            room_schema.pop("matching_pairs")
        elif room_type == "evidence_selection":
            room_schema.pop("choices")
            room_schema.pop("matching_pairs")
        elif room_type == "matching":
            room_schema.pop("choices")
            room_schema.pop("evidence_statements")
        elif room_type == "short_answer":
            room_schema.pop("choices")
            room_schema.pop("evidence_statements")
            room_schema.pop("matching_pairs")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are generating a grounded escape-room room. "
                    "Use ONLY the provided chunk text. "
                    "Return valid JSON only (no markdown, no extra text)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Difficulty: {difficulty}\n\n"
                    f"Topic: {topic}\n\n"
                    f"Chunks (use only these):\n{chunk_texts}\n\n"
                    "Return strict JSON matching this schema (fill all fields, no empty strings):\n"
                    + json.dumps(room_schema)
                ),
            },
        ]
        resp = self.azure.create_chat_completion(messages, response_format={"type": "json_object"})
        data = self._extract_json(resp.choices[0].message.content)
        data = self._normalize_room_schema(data)
        # Ensure used_fallback flag.
        data["used_fallback"] = True
        return data

    def _safe_log(self, run_data: Dict[str, Any], msg: str) -> None:
        # Never log secrets or full documents.
        run_id = run_data.get("run_id") or "unknown_run"
        print(f"[GameService] run_id={run_id} {msg}")

    def _strip_markdown_fences(self, s: str) -> str:
        s = (s or "").strip()
        if s.startswith("```"):
            # Remove leading ```json / ``` and trailing ```
            s = s.split("\n", 1)[-1]
            if s.endswith("```"):
                s = s[: -3]
        return s.strip()

    def _normalize_room_schema(self, room: Dict[str, Any]) -> Dict[str, Any]:
        # Accept harmless schema variations.
        out = dict(room)
        if "conceptual_hint" not in out and "hint" in out:
            out["conceptual_hint"] = out.get("hint")
        if "correct_answer" not in out and "answer" in out:
            out["correct_answer"] = out.get("answer")
        if "choices" not in out and "options" in out:
            out["choices"] = out.get("options")

        # Evidence selection normalization: acceptable_answers must be [correct_answer].
        if out.get("type") == "evidence_selection":
            ca = out.get("correct_answer")
            if isinstance(ca, str):
                out["correct_answer"] = ca.strip()
                out["acceptable_answers"] = [out["correct_answer"]]
        return out

    def _validate_game(self, game: Dict[str, Any]) -> Tuple[bool, str]:
        required_top = [
            "game_title",
            "subject",
            "mission_briefing",
            "final_escape_message",
            "rooms",
        ]
        for k in required_top:
            if k not in game or game[k] is None:
                return False, f"Missing required field: {k}"

        rooms = game.get("rooms")
        if not isinstance(rooms, list) or len(rooms) != 4:
            return False, "Game must contain exactly four rooms."

        seen_ids = set()
        for room in rooms:
            if not isinstance(room, dict):
                return False, "Each room must be an object."
            for field in [
                "id",
                "type",
                "title",
                "story",
                "topic",
                "question",
                "correct_answer",
                "acceptable_answers",
                "explanation",
                "conceptual_hint",
                "reward",
                "source_chunk_ids",
            ]:
                if field not in room:
                    return False, f"Room missing field: {field}"
                if room[field] is None or (isinstance(room[field], str) and not room[field].strip()):
                    return False, f"Room field cannot be empty: {field}"

            rid = room["id"]
            rtype = room["type"]

            # Accept integer room ids 1..4 by mapping to room_type strings.
            if isinstance(rid, int):
                int_to_type = {1: "multiple_choice", 2: "evidence_selection", 3: "matching", 4: "short_answer"}
                rid = int_to_type.get(rid)
                room["id"] = rid
            if rid not in self.ROOM_IDS:
                return False, f"Invalid room id: {rid}"
            if rtype not in self.ROOM_TYPES:
                return False, f"Invalid room type: {rtype}"
            if rid != rtype:
                # If rid was mapped from int, it should now match.
                return False, "Room id must match room type."
            if rid in seen_ids:
                return False, "Duplicate room id detected."
            seen_ids.add(rid)

            # Type-specific validation
            if rtype == "multiple_choice":
                choices = room.get("choices")
                if not isinstance(choices, list) or len(choices) != 4:
                    return False, "multiple_choice must have exactly four choices."
                if any((c is None or (isinstance(c, str) and not c.strip())) for c in choices):
                    return False, "multiple_choice choices cannot be empty."

            if rtype == "evidence_selection":
                ev = room.get("evidence_statements")
                if not isinstance(ev, list) or len(ev) != 3:
                    return False, "evidence_selection must have exactly three evidence_statements."
                if any((c is None or (isinstance(c, str) and not c.strip())) for c in ev):
                    return False, "evidence_statements cannot be empty."

            if rtype == "matching":
                pairs = room.get("matching_pairs")
                if not isinstance(pairs, list) or len(pairs) != 4:
                    return False, "matching must have exactly four matching_pairs."
                # Each pair should be a 2-item list or dict with left/right.
                for p in pairs:
                    if isinstance(p, dict):
                        if not p.get("left") or not p.get("right"):
                            return False, "matching_pairs dict entries must have left/right."
                    elif isinstance(p, list) and len(p) == 2:
                        if not p[0] or not p[1]:
                            return False, "matching_pairs list entries cannot be empty."
                    else:
                        return False, "matching_pairs must be list of dicts or 2-item lists."

            if rtype == "short_answer":
                acc = room.get("acceptable_answers")
                if not isinstance(acc, list) or len(acc) < 1:
                    return False, "short_answer acceptable_answers must be a non-empty list."
                if any((a is None or (isinstance(a, str) and not a.strip())) for a in acc):
                    return False, "short_answer acceptable_answers cannot be empty."

        if seen_ids != self.ROOM_IDS:
            return False, "Rooms must include all required room ids."

        return True, ""

    def _validate_single_room(self, room: Dict[str, Any], room_index: int, topics: List[str], room_types: List[str], retrieved_ids: List[str]) -> Tuple[bool, str]:
        # Validate by embedding into a full game shape with placeholders.
        # Placeholders are type-correct so they won't fail validation.
        placeholder_rooms: List[Dict[str, Any]] = []
        for i, rt in enumerate(room_types):
            base = {
                "id": rt,
                "type": rt,
                "title": "tmp",
                "story": "tmp",
                "topic": topics[i],
                "question": "tmp",
                "correct_answer": "tmp",
                "acceptable_answers": ["tmp"],
                "explanation": "tmp",
                "conceptual_hint": "tmp",
                "reward": "tmp",
                "source_chunk_ids": retrieved_ids,
            }
            if rt == "multiple_choice":
                base["choices"] = ["a", "b", "c", "d"]
            elif rt == "evidence_selection":
                base["evidence_statements"] = ["a", "b", "c"]
            elif rt == "matching":
                base["matching_pairs"] = [["a","b"],["c","d"],["e","f"],["g","h"]]
            elif rt == "short_answer":
                base["acceptable_answers"] = ["tmp"]
            placeholder_rooms.append(base)

        placeholder_rooms[room_index] = room
        candidate_game = {
            "game_title": "tmp",
            "subject": "tmp",
            "mission_briefing": "tmp",
            "final_escape_message": "tmp",
            "rooms": placeholder_rooms,
        }
        return self._validate_game(candidate_game)

    def _extract_json(self, text: str) -> Dict[str, Any]:
        # Try to parse strict JSON from the model output.
        cleaned = self._strip_markdown_fences(text)
        return json.loads(cleaned)

    def _generate_topics(self, original_text: str) -> List[str]:
        raise NotImplementedError("Use _generate_topics_from_chunks instead")

    def _generate_topics_from_chunks(self, run_data: Dict[str, Any], chunks: List[str], chunk_ids: List[str]) -> List[str]:
        # Create a short overview from representative chunks only.
        # Limit to avoid sending the full document.
        sample_n = min(8, len(chunks))
        step = max(1, len(chunks) // sample_n)
        sample = []
        for i in range(0, len(chunks), step):
            if len(sample) >= sample_n:
                break
            sample.append(f"[{chunk_ids[i]}] {chunks[i][:1200]}")

        overview = "\n\n".join(sample)
        self._safe_log(run_data, "topic_generation_started")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are generating study topics for an escape-room game. "
                    "Return valid JSON only (no markdown, no extra text). "
                    "Output exactly: {\"topics\": [t1,t2,t3,t4]}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Study material excerpts (representative chunks):\n{overview}\n\n"
                    "Return JSON only with key topics (array of exactly 4 strings)."
                ),
            },
        ]
        resp = self.azure.create_chat_completion(messages, response_format={"type": "json_object"})
        content = resp.choices[0].message.content
        data = self._extract_json(content)
        self._safe_log(run_data, f"topic_json_received topics_count={len(data.get('topics',[]) ) if isinstance(data.get('topics'), list) else 'not_list'}")

        topics = data.get("topics")
        if not isinstance(topics, list) or len(topics) != 4 or any((not isinstance(t, str) or not t.strip()) for t in topics):
            raise ValueError("Model did not return exactly four non-empty topics.")
        return [t.strip() for t in topics]

    def _retrieve_chunks_for_topic(
        self,
        topic: str,
        embeddings,
        chunks: List[str],
        chunk_ids: List[str],
        top_k: int = 3,
    ) -> List[Tuple[str, str]]:
        results = self.rag.search_chunks(topic, embeddings, chunks, top_k=top_k)
        # Map back to chunk_ids by matching chunk text.
        # (We keep it simple; chunk texts are unique enough for this foundation.)
        out: List[Tuple[str, str]] = []
        for r in results:
            chunk_text = r["chunk"]
            idx = chunks.index(chunk_text)
            out.append((chunk_ids[idx], chunk_text))
        return out

    def _generate_room(
        self,
        room_type: str,
        topic: str,
        room_chunks: List[Tuple[str, str]],
        difficulty: str,
    ) -> Dict[str, Any]:
        chunk_ids = [cid for cid, _ in room_chunks]
        # Limit excerpt size to keep prompts reasonable.
        def _truncate(s: str, limit: int = 1500) -> str:
            s = s or ""
            if len(s) <= limit:
                return s
            return s[:limit] + "…"

        chunk_texts = "\n\n".join([f"[{cid}] {_truncate(txt)}" for cid, txt in room_chunks])

        prompt = (
            "You are generating a grounded escape-room room. "
            "Use ONLY the provided chunk text. "
            "Return valid JSON only (no markdown, no extra text). "
            "Do not include any answers outside the JSON."
        )

        room_schema = {
            "id": room_type,
            "type": room_type,
            "title": "...",
            "story": "...",
            "topic": topic,
            "question": "...",
            "choices": ["...", "...", "...", "..."],
            "evidence_statements": ["...", "...", "..."],
            "matching_pairs": [["...","..."],["...","..."],["...","..."],["...","..."]],
            "correct_answer": "...",
            "acceptable_answers": ["..."],
            "explanation": "...",
            "conceptual_hint": "...",
            "reward": "...",
            "source_chunk_ids": chunk_ids,
        }

        # We will ask for only the relevant fields per room type.
        if room_type == "multiple_choice":
            room_schema.pop("evidence_statements")
            room_schema.pop("matching_pairs")
        elif room_type == "evidence_selection":
            room_schema.pop("choices")
            room_schema.pop("matching_pairs")
            # Evidence selection: player selects exactly ONE evidence statement.
            # correct_answer must be exactly one of evidence_statements.
            # acceptable_answers must contain exactly that correct_answer.
            room_schema["acceptable_answers"] = ["..."]
        elif room_type == "matching":
            room_schema.pop("choices")
            room_schema.pop("evidence_statements")
        elif room_type == "short_answer":
            room_schema.pop("choices")
            room_schema.pop("evidence_statements")
            room_schema.pop("matching_pairs")

        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    f"Difficulty: {difficulty}\n\n"
                    f"Topic: {topic}\n\n"
                    f"Chunks (use only these):\n{chunk_texts}\n\n"
                    "Return strict JSON matching this schema (fill all fields, no empty strings).\n"
                    "For evidence_selection: ensure evidence_statements has exactly 3 unique full statements; "
                    "set correct_answer to exactly one of those statements; "
                    "set acceptable_answers to a list containing exactly that correct_answer.\n"
                    + json.dumps(room_schema)
                ),
            },
        ]

        resp = self.azure.create_chat_completion(messages, response_format={"type": "json_object"})
        content = resp.choices[0].message.content
        data = self._extract_json(content)
        return self._normalize_room_schema(data)

    def generate_game(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a grounded game with per-room reliability.

        - Generate and validate each room independently.
        - Retry each failed room up to two times.
        - Preserve successfully generated grounded rooms.
        - Use fallback only for the individual room that still fails.
        - Fallback is built deterministically from the real retrieved topic + retrieved source chunks.
        """
        if "run_id" not in run_data:
            run_data["run_id"] = run_data.get("filename") or "unknown_run"

        difficulty = run_data.get("difficulty", "easy")
        embeddings = run_data["embeddings"]
        chunks_struct = run_data["chunks"]
        chunk_ids = [c["chunk_id"] for c in chunks_struct]
        chunks = [c["text"] for c in chunks_struct]

        topics = self._generate_topics_from_chunks(run_data, chunks, chunk_ids)

        room_types = ["multiple_choice", "evidence_selection", "matching", "short_answer"]
        room_ids = [1, 2, 3, 4]

        rooms: List[Dict[str, Any]] = []
        fallback_count = 0

        for room_number, (room_type, room_id, topic) in enumerate(zip(room_types, room_ids, topics), start=1):
            room_chunks = self._retrieve_chunks_for_topic(topic, embeddings, chunks, chunk_ids, top_k=3)
            retrieved_ids = [cid for cid, _ in room_chunks]

            self._safe_log(run_data, f"room_number={room_number} room_type={room_type} topic={topic}")
            self._safe_log(run_data, f"retrieved_source_chunk_ids room_number={room_number} ids={retrieved_ids}")

            room_obj: Dict[str, Any] | None = None
            used_fallback = False
            last_err = ""

            # attempt=1..3 (initial + 2 retries)
            for attempt in range(1, 4):
                self._safe_log(run_data, f"room_generation_started room_number={room_number} room_type={room_type} attempt={attempt}")
                try:
                    candidate = self._generate_room(room_type, topic, room_chunks, difficulty)
                    candidate = self._normalize_room_schema(candidate)
                    # Force ids/types and required topic.
                    candidate["id"] = room_id
                    candidate["type"] = room_type
                    candidate["topic"] = topic
                    candidate["conceptual_hint"] = candidate.get("conceptual_hint") or candidate.get("hint")
                    candidate["correct_answer"] = candidate.get("correct_answer") or candidate.get("answer")
                    candidate["source_chunk_ids"] = retrieved_ids

                    ok, err = self._validate_game({
                        "game_title": "tmp",
                        "subject": "tmp",
                        "mission_briefing": "tmp",
                        "final_escape_message": "tmp",
                        "rooms": [
                            # placeholders for other rooms
                            {
                                "id": 1,
                                "type": "multiple_choice",
                                "title": "tmp",
                                "story": "tmp",
                                "topic": topics[0],
                                "question": "tmp",
                                "choices": ["a", "b", "c", "d"],
                                "correct_answer": "a",
                                "acceptable_answers": ["a"],
                                "explanation": "tmp",
                                "conceptual_hint": "tmp",
                                "reward": "tmp",
                                "source_chunk_ids": retrieved_ids,
                            },
                            {
                                "id": 2,
                                "type": "evidence_selection",
                                "title": "tmp",
                                "story": "tmp",
                                "topic": topics[1],
                                "question": "tmp",
                                "evidence_statements": ["a", "b", "c"],
                                "correct_answer": "a",
                                "acceptable_answers": ["a"],
                                "explanation": "tmp",
                                "conceptual_hint": "tmp",
                                "reward": "tmp",
                                "source_chunk_ids": retrieved_ids,
                            },
                            {
                                "id": 3,
                                "type": "matching",
                                "title": "tmp",
                                "story": "tmp",
                                "topic": topics[2],
                                "question": "tmp",
                                "matching_pairs": [["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]],
                                "correct_answer": "a",
                                "acceptable_answers": ["a"],
                                "explanation": "tmp",
                                "conceptual_hint": "tmp",
                                "reward": "tmp",
                                "source_chunk_ids": retrieved_ids,
                            },
                            {
                                "id": 4,
                                "type": "short_answer",
                                "title": "tmp",
                                "story": "tmp",
                                "topic": topics[3],
                                "question": "tmp",
                                "acceptable_answers": ["tmp"],
                                "correct_answer": "tmp",
                                "explanation": "tmp",
                                "conceptual_hint": "tmp",
                                "reward": "tmp",
                                "source_chunk_ids": retrieved_ids,
                            },
                        ],
                    })

                    if ok:
                        room_obj = candidate
                        break
                    last_err = err
                    self._safe_log(run_data, f"room_validation_error room_number={room_number} attempt={attempt} err={err}")
                except Exception as e:
                    last_err = str(e)
                    self._safe_log(run_data, f"room_json_parse_or_validation_failure room_number={room_number} attempt={attempt} err={last_err}")

            if room_obj is None:
                used_fallback = True
                fallback_count += 1
                self._safe_log(run_data, f"room_fallback_used room_number={room_number} used_fallback=True last_err={last_err}")
                room_obj = self._build_room_fallback_from_retrieval(room_type, topic, room_chunks, difficulty)
                room_obj["id"] = room_id
                room_obj["type"] = room_type
                room_obj["topic"] = topic
                room_obj["conceptual_hint"] = room_obj.get("conceptual_hint") or room_obj.get("hint")
                room_obj["correct_answer"] = room_obj.get("correct_answer") or room_obj.get("answer")
                room_obj["source_chunk_ids"] = retrieved_ids
                room_obj["used_fallback"] = True
            else:
                room_obj["used_fallback"] = False

            # Ensure no generic fallback topic text leaks.
            if isinstance(room_obj.get("topic"), str) and "Fallback topic" in room_obj["topic"]:
                room_obj["topic"] = topic

            # Ensure required nonempty fields.
            required_fields = [
                "title",
                "topic",
                "story",
                "question",
                "conceptual_hint",
                "explanation",
                "reward",
                "source_chunk_ids",
            ]
            for k in required_fields:
                if k not in room_obj or room_obj[k] is None or (isinstance(room_obj[k], str) and not room_obj[k].strip()):
                    used_fallback = True
                    fallback_count += 1
                    room_obj = self._build_room_fallback_from_retrieval(room_type, topic, room_chunks, difficulty)
                    room_obj["id"] = room_id
                    room_obj["type"] = room_type
                    room_obj["topic"] = topic
                    room_obj["used_fallback"] = True
                    break

            rooms.append(room_obj)

        # Top-level metadata
        meta_messages = [
            {
                "role": "system",
                "content": "Generate strict JSON for game metadata only. Return valid JSON only (no markdown).",
            },
            {
                "role": "user",
                "content": (
                    f"Subject source filename: {run_data.get('filename')}\n"
                    f"Topics: {topics}\n\n"
                    "Return strict JSON with keys: game_title, subject, mission_briefing, final_escape_message."
                ),
            },
        ]
        meta_resp = self.azure.create_chat_completion(meta_messages, response_format={"type": "json_object"})
        meta = self._extract_json(meta_resp.choices[0].message.content)

        game = {
            "game_title": meta.get("game_title", "StudyBreakout"),
            "subject": meta.get("subject", "AP Statistics"),
            "mission_briefing": meta.get("mission_briefing", ""),
            "final_escape_message": meta.get("final_escape_message", ""),
            "rooms": rooms,
            "fallback_count": fallback_count,
        }

        return game
