import os
import glob
import json
import pickle
import sys

# Ensure project root is on sys.path so we can import app.py.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import create_app


def _pick_run_id(app):
    runs_dir = os.path.join(app.root_path, "data", "runs")
    paths = glob.glob(os.path.join(runs_dir, "*.pkl"))
    if not paths:
        raise RuntimeError("No run pickles found in data/runs")
    # Prefer a run that already has a generated game with strict Room 2 schema.
    for p in paths:
        with open(p, "rb") as f:
            rd = pickle.load(f)
        if not (isinstance(rd, dict) and isinstance(rd.get("game"), dict) and rd["game"].get("rooms")):
            continue
        rooms = rd["game"].get("rooms") or []
        if len(rooms) != 4:
            continue
        r2 = rooms[1]
        if r2.get("type") != "evidence_selection":
            continue
        if not isinstance(r2.get("evidence_statements"), list) or len(r2.get("evidence_statements")) != 3:
            continue
        if not isinstance(r2.get("correct_answer"), str) or not r2.get("correct_answer").strip():
            continue
        acc = r2.get("acceptable_answers")
        if not isinstance(acc, list) or len(acc) != 1:
            continue
        return os.path.basename(p).replace(".pkl", "")
    return os.path.basename(paths[0]).replace(".pkl", "")


def _load_run(app, run_id):
    run_path = os.path.join(app.root_path, "data", "runs", f"{run_id}.pkl")
    with open(run_path, "rb") as f:
        return pickle.load(f)


def _post_json(client, url, payload):
    res = client.post(url, data=json.dumps(payload), content_type="application/json")
    try:
        data = res.get_json()
    except Exception:
        data = None
    return res.status_code, data


def main():
    app = create_app()
    app.testing = True
    client = app.test_client()

    run_id = _pick_run_id(app)
    run_data = _load_run(app, run_id)
    assert isinstance(run_data.get("game"), dict)
    rooms = run_data["game"]["rooms"]
    assert len(rooms) == 4

    # Start a fresh session by calling /restart-game.
    code, data = _post_json(client, "/restart-game", {"run_id": run_id})
    assert code == 200 and data.get("ok") is True

    # Room 1: wrong answer reduces score by 75.
    r1 = rooms[0]
    wrong = None
    for c in r1.get("choices", []):
        if c not in (r1.get("acceptable_answers") or []):
            wrong = c
            break
    assert wrong is not None

    code, data = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 0, "answer": wrong})
    assert code == 200
    assert data["correct"] is False
    assert data["score"] == 925  # 1000 - 75

    # Duplicate identical submission does not subtract points twice.
    code2, data2 = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 0, "answer": wrong})
    assert code2 in (409, 400)

    # Room 1: correct answer unlocks Room 2.
    correct_choice = (r1.get("acceptable_answers") or [None])[0]
    code, data = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 0, "answer": correct_choice})
    assert code == 200
    assert data["correct"] is True
    assert data["next_room_index"] == 1

    # Room 2: correct evidence selection unlocks Room 3.
    r2 = rooms[1]
    # Submit the single correct evidence statement.
    correct_ev = r2.get("correct_answer")
    assert isinstance(correct_ev, str) and correct_ev.strip()
    code, data = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 1, "answer": correct_ev})
    assert code == 200
    assert data["correct"] is True
    assert data["next_room_index"] == 2

    # Room 3: incorrect matching does not advance.
    r3 = rooms[2]
    acceptable_match = r3.get("acceptable_answers")
    assert isinstance(acceptable_match, list) and len(acceptable_match) >= 1

    # Server expects a list of right indices aligned to left order.
    # If acceptable_answers are stored as strings, fall back to a generated wrong mapping.
    if all(isinstance(x, int) for x in acceptable_match):
        wrong_match = acceptable_match.copy()
        n = len(r3.get("left_terms") or r3.get("left") or acceptable_match)
        if not isinstance(n, int) or n <= 0:
            n = 4
        wrong_match[0] = (wrong_match[0] + 1) % n
    else:
        # Build a wrong mapping by shifting the first right index.
        n = len(r3.get("left_terms") or r3.get("left") or r3.get("right_terms") or r3.get("right") or [])
        if not isinstance(n, int) or n <= 0:
            n = 4
        wrong_match = [1] + [0] * (n - 1)

    code, data = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 2, "answer": wrong_match})
    assert code == 200
    assert data["correct"] is False
    assert data["next_room_index"] == 2

    # Room 3: correct matching unlocks Room 4.
    # Submit the server-expected correct mapping.
    correct_match = acceptable_match
    if not all(isinstance(x, int) for x in acceptable_match):
        # If stored as strings, use the UI's expected mapping format from room fields.
        # Prefer explicit right_indices if present.
        correct_match = r3.get("right_indices") or r3.get("acceptable_right_indices") or acceptable_match

    code, data = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 2, "answer": correct_match})
    assert code == 200
    assert data["correct"] is True
    assert data["next_room_index"] == 3

    # Room 4: exact normalized answer completes the game.
    r4 = rooms[3]
    acceptable_sa = r4.get("acceptable_answers")
    assert isinstance(acceptable_sa, list) and len(acceptable_sa) >= 1
    exact = acceptable_sa[0]
    code, data = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 3, "answer": exact})
    assert code == 200
    assert data["correct"] is True
    assert data["game_completed"] is True

    # Locked room skipping returns 403.
    code, data = _post_json(client, "/api/answer", {"run_id": run_id, "room_index": 0, "answer": r1.get("choices", [])[0]})
    # After completion, current_room should be 4; room_index 0 should be locked.
    assert code == 403

    # Refresh persistence: call /api/gamestate and ensure current_room is preserved.
    code, data = _post_json(client, "/api/gamestate", {"run_id": run_id})
    assert code == 200
    assert data["completed_rooms"] == 4

    # Restart resets gameplay but preserves run.
    code, data = _post_json(client, "/restart-game", {"run_id": run_id})
    assert code == 200 and data.get("ok") is True
    run_data2 = _load_run(app, run_id)
    assert run_data2.get("game") is not None
    code, data = _post_json(client, "/api/gamestate", {"run_id": run_id})
    assert data["current_room"] == 0

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
