import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import create_app


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_missing_run_id_art_status():
    c = _client()
    res = c.get('/api/art-status')
    assert res.status_code in (400, 302)


def test_invalid_run_id_art_status():
    c = _client()
    res = c.get('/api/art-status?run_id=not-a-uuid')
    assert res.status_code == 400


def test_invalid_run_id_art_retry():
    c = _client()
    res = c.post('/api/retry-art', json={'run_id': 'bad'})
    assert res.status_code == 400


def test_invalid_run_id_replay_new():
    c = _client()
    res = c.post('/api/replay-new', json={'base_run_id': 'bad'})
    assert res.status_code == 400


def test_valid_run_id_format_normalizes():
    c = _client()
    rid = str(uuid.uuid4())
    # Should not 500 due to path traversal; may 400/404 due to missing run file.
    res = c.get(f'/api/art-status?run_id={rid}')
    assert res.status_code in (400, 404)
