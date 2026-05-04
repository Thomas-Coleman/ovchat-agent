from agent.sessions import SessionManager, Session


def test_create_session_returns_session_with_uuid(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    session = mgr.create_session()
    assert isinstance(session, Session)
    assert len(session.id) == 36  # UUID4 format: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
    assert session.created_at is not None
    assert session.preview is None


def test_list_sessions_empty(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    assert mgr.list_sessions() == []


def test_list_sessions_returns_all_created(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    s1 = mgr.create_session()
    s2 = mgr.create_session()
    sessions = mgr.list_sessions()
    ids = [s.id for s in sessions]
    assert len(sessions) == 2
    assert s1.id in ids
    assert s2.id in ids


def test_set_preview_truncates_to_120_chars(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    s = mgr.create_session()
    mgr.set_preview(s.id, "x" * 200)
    result = mgr.list_sessions()[0]
    assert len(result.preview) == 120


def test_set_preview_stores_text(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    s = mgr.create_session()
    mgr.set_preview(s.id, "What are my SLO notes?")
    result = mgr.list_sessions()[0]
    assert result.preview == "What are my SLO notes?"


def test_get_session_returns_existing(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    created = mgr.create_session()
    fetched = mgr.get_session(created.id)
    assert fetched.id == created.id


def test_get_session_missing_returns_none(tmp_path):
    mgr = SessionManager(str(tmp_path / "sessions.db"))
    assert mgr.get_session("no-such-id") is None
