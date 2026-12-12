import voice_harness


def test_imports():
    assert voice_harness.__version__


async def test_sessions_endpoint_counts_active_sessions():
    import httpx

    from voice_harness import server

    app = server.create_app("fake")
    c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")
    assert (await c.get("/api/sessions")).json() == {"active": 0, "live": 0, "realtime": 0}
    server.ACTIVE_SESSIONS["realtime"] += 1
    try:
        assert (await c.get("/api/sessions")).json()["active"] == 1
    finally:
        server.ACTIVE_SESSIONS["realtime"] -= 1
