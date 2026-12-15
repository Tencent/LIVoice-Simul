"""Exercise the live transport and onset gate without GPU weights."""
import asyncio
import threading
import wave

import pytest

aiohttp = pytest.importorskip("aiohttp")
np = pytest.importorskip("numpy")
from aiohttp import WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer

from inference import realtime_client, realtime_server
from inference.realtime_client import translate
from inference.realtime_protocol import EOS, PCM, pack_json, unpack_json
from inference.realtime_runtime import LiveStream
from inference.realtime_vad import FRAME, SilenceResetGate
from inference.realtime_server import create_app


class Detector:
    def reset(self):
        pass

    def score(self, frame):
        return float(np.max(frame) > 0.5)


def test_leading_vad_keeps_preroll_and_midstream_silence():
    gate = SilenceResetGate(Detector())
    quiet = np.zeros(FRAME * 13, dtype=np.float32)
    speech = np.ones(FRAME * 2, dtype=np.float32)
    assert not list(gate.push(quiet))
    assert not list(gate.push(speech[:FRAME + 10]))
    tail = np.zeros(217, dtype=np.float32)
    heard = list(gate.push(np.concatenate((speech[FRAME + 10:], tail))))
    heard.extend(gate.push(tail, final=True))
    np.testing.assert_array_equal(np.concatenate(heard), np.concatenate((quiet[-10 * FRAME:], speech, tail, tail)))


class Session:
    def __init__(self, on_text, on_pcm):
        self.on_text = on_text
        self.on_pcm = on_pcm
        self.text = ""
        self.stop = None
        self.closed = False

    def push(self, _samples):
        self.text += "hi"
        self.on_text("hi")
        self.on_pcm(np.array([-0.5, 0.5], dtype=np.float32))

    def finish(self):
        self.stop = "eos"

    def close(self):
        self.closed = True


def fake_worker(sessions):
    def load_factory():
        def make_session(on_text, on_pcm):
            session = Session(on_text, on_pcm)
            sessions.append(session)
            return session

        return lambda _direction, emit: LiveStream(Detector(), make_session, emit)

    return load_factory


async def wait_for_idle(client):
    async with asyncio.timeout(2):
        while True:
            async with client.get("/healthz") as response:
                if (await response.json())["available_streams"]:
                    return
            await asyncio.sleep(0.01)


def test_live_websocket_wav_replay_and_disconnect(tmp_path):
    sessions = []

    async def round_trip():
        async with TestClient(TestServer(create_app(fake_worker(sessions)))) as client:
            url = client.make_url("/ws/live")
            audio = np.full(2 * FRAME, 25000, dtype="<i2").tobytes()
            with wave.open(str(tmp_path / "in.wav"), "wb") as source:
                source.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                source.writeframes(audio)
            with wave.open(str(tmp_path / "in.wav"), "rb") as source:
                final = await translate(url, "zh2en", source, tmp_path / "out.wav")
            assert final["text"] == "hi" and final["stop"] == "eos"
            with wave.open(str(tmp_path / "out.wav"), "rb") as output:
                assert (output.getframerate(), output.getnchannels(), output.getsampwidth()) == (24000, 1, 2)
                assert output.readframes(3) == np.array([-16383, 16383], dtype="<i2").tobytes()

            with pytest.raises(WSServerHandshakeError) as exc:
                await client.ws_connect("/ws/live", origin="https://example.org")
            assert exc.value.status == 403

            async with client.ws_connect("/ws/live") as invalid:
                await invalid.send_bytes(pack_json(direction=["en2zh"]))
                assert unpack_json(await invalid.receive_bytes())["event"] == "error"

            async with client.ws_connect("/ws/live") as ws:
                await ws.send_bytes(pack_json(direction="ko2en"))
                ready = unpack_json(await ws.receive_bytes())
                assert ready["session_config"] == dict(
                    direction="ko2en", chunk_ms=1920, write_threshold=0.2, silence_reset_sec=3.0,
                    silence_reset_soft_eos=False, silence_reset_fade_in_ms=10)
                async with client.ws_connect("/ws/live") as busy:
                    await busy.send_bytes(pack_json(direction="en2zh"))
                    assert "busy" in unpack_json(await busy.receive_bytes())["error"]
                await ws.send_bytes(PCM + audio)
                assert unpack_json(await ws.receive_bytes())["text"] == "hi"
                assert (await ws.receive_bytes()).startswith(PCM)
                # Exit before EOS to exercise the abort path.

            await wait_for_idle(client)
            assert len(sessions) == 2 and all(s.closed for s in sessions)

            async with client.get("/api/test/status") as status:
                assert (await status.json())["available_streams"] == 1
            async with client.ws_connect("/ws/test/live") as silent:
                await silent.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await silent.receive_bytes())["session_config"]["write_threshold"] == 0.5
                await silent.send_bytes(PCM + bytes(2 * FRAME))
                await silent.send_bytes(EOS)
                assert unpack_json(await silent.receive_bytes())["final"]["stop"] == "no_speech"
            assert len(sessions) == 2

    asyncio.run(asyncio.wait_for(round_trip(), timeout=15))


def test_idle_timeout_ignores_pings_and_releases_slot():
    sessions = []

    async def round_trip():
        app = create_app(fake_worker(sessions), idle_timeout=0.15)
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws/live") as ws:
                await ws.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await ws.receive_bytes())["event"] == "ready"
                await ws.send_bytes(PCM + np.full(2 * FRAME, 25000, dtype="<i2").tobytes())
                assert unpack_json(await ws.receive_bytes())["event"] == "text"
                assert (await ws.receive_bytes()).startswith(PCM)

                async def ping_continuously():
                    while True:
                        await ws.ping()
                        await asyncio.sleep(0.01)

                pings = asyncio.create_task(ping_continuously())
                try:
                    timed_out = unpack_json(await ws.receive_bytes())
                    assert timed_out["event"] == "error" and timed_out["ok"] is False
                    assert timed_out["code"] == "idle_timeout"
                    await wait_for_idle(client)
                    assert len(sessions) == 1 and sessions[0].closed
                finally:
                    pings.cancel()
                    await asyncio.gather(pings, return_exceptions=True)

            async with client.ws_connect("/ws/live") as next_ws:
                await next_ws.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await next_ws.receive_bytes())["event"] == "ready"
                await next_ws.send_bytes(EOS)
                assert unpack_json(await next_ws.receive_bytes())["event"] == "done"

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))


def test_idle_timeout_releases_slot_if_control_write_stalls(monkeypatch):
    async def round_trip():
        stalled = asyncio.Event()
        original_send = web.WebSocketResponse.send_bytes

        async def stalled_send(ws, data, *args, **kwargs):
            if unpack_json(data).get("code") == "idle_timeout":
                stalled.set()
                await asyncio.Future()
            return await original_send(ws, data, *args, **kwargs)

        monkeypatch.setattr(web.WebSocketResponse, "send_bytes", stalled_send)
        monkeypatch.setattr(realtime_server, "SEND_TIMEOUT", 0.1)
        app = create_app(fake_worker([]), idle_timeout=0.1)
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws/live") as ws:
                await ws.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await ws.receive_bytes())["event"] == "ready"
                await stalled.wait()
                await wait_for_idle(client)

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))


def test_max_session_duration_flushes_and_releases_slot():
    sessions = []

    async def round_trip():
        app = create_app(fake_worker(sessions), max_session_sec=0.2)
        async with TestClient(TestServer(app)) as client:
            async with client.get("/api/test/status") as response:
                assert (await response.json())["max_sec"] == 0.2
            async with client.ws_connect("/ws/test/live") as ws:
                await ws.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await ws.receive_bytes())["max_sec"] == 0.2
                await ws.send_bytes(PCM + np.full(2 * FRAME, 25000, dtype="<i2").tobytes())
                assert unpack_json(await ws.receive_bytes())["event"] == "text"
                assert (await ws.receive_bytes()).startswith(PCM)
                limit = unpack_json(await ws.receive_bytes())
                assert limit["event"] == "limit" and limit["code"] == "max_duration_reached"
                assert limit["max_sec"] == 0.2
                done = unpack_json(await ws.receive_bytes())
                assert done["event"] == "done" and done["final"]["limit_reached"]
                assert done["final"]["text"] == "hi" and done["final"]["stop"] == "eos"
            await wait_for_idle(client)
            assert len(sessions) == 1 and sessions[0].closed

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))


def test_max_session_duration_preserves_an_in_progress_push():
    async def round_trip():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        resume = threading.Event()
        pushed = []

        class SlowStream(LiveStream):
            def push(self, payload):
                loop.call_soon_threadsafe(started.set)
                assert resume.wait(timeout=3)
                pushed.append(payload)
                super().push(payload)

        def load_factory():
            return lambda _direction, emit: SlowStream(Detector(), Session, emit)

        app = create_app(load_factory, max_session_sec=0.5)
        audio = np.full(2 * FRAME, 25000, dtype="<i2").tobytes()
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws/live") as ws:
                try:
                    await ws.send_bytes(pack_json(direction="en2zh"))
                    assert unpack_json(await ws.receive_bytes())["event"] == "ready"
                    await ws.send_bytes(PCM + audio)
                    await started.wait()
                    await ws.send_bytes(PCM + audio)
                    await ws.send_bytes(EOS)
                    await asyncio.sleep(0.55)
                finally:
                    resume.set()
                assert unpack_json(await ws.receive_bytes())["event"] == "text"
                assert (await ws.receive_bytes()).startswith(PCM)
                assert unpack_json(await ws.receive_bytes())["event"] == "limit"
                done = unpack_json(await ws.receive_bytes())
                assert done["event"] == "done" and done["final"]["limit_reached"]
                assert pushed == [audio]
            await wait_for_idle(client)

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))


def test_replay_client_stops_sending_at_session_limit(tmp_path, monkeypatch):
    source_path = tmp_path / "in.wav"
    output_path = tmp_path / "out.wav"
    with wave.open(str(source_path), "wb") as source:
        source.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        source.writeframes(np.full(2 * 16000, 25000, dtype="<i2").tobytes())

    async def round_trip():
        first_write = asyncio.Event()
        write_finished = asyncio.Event()
        received_done = asyncio.Event()
        sent = []

        original_send = aiohttp.ClientWebSocketResponse.send_bytes
        original_receive = realtime_client.receive_translation

        async def send_bytes(ws, data):
            await original_send(ws, data)
            if data[:1] in (PCM, EOS):
                sent.append(data[:1])
                first_write.set()
                await write_finished.wait()

        async def receive_translation(ws, target, stop_sending):
            final = await original_receive(ws, target, stop_sending)
            assert stop_sending.is_set()
            received_done.set()
            return final

        monkeypatch.setattr(aiohttp.ClientWebSocketResponse, "send_bytes", send_bytes)
        monkeypatch.setattr(realtime_client, "receive_translation", receive_translation)

        app = create_app(fake_worker([]), max_session_sec=0.5)
        async with TestClient(TestServer(app)) as client:
            with wave.open(str(source_path), "rb") as source:
                replay = asyncio.create_task(translate(client.make_url("/ws/live"), "zh2en", source, output_path))
                try:
                    await first_write.wait()
                    await received_done.wait()
                    await asyncio.sleep(0)
                    assert not replay.done()
                finally:
                    write_finished.set()
                    final = await replay
            assert sent == [PCM]
            assert final["limit_reached"] and final["in_dur_sec"] == pytest.approx(0.1)
            with wave.open(str(output_path), "rb") as output:
                assert output.getframerate() == 24000 and output.getnframes() > 0
            await wait_for_idle(client)

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))


def test_websocket_origin_allowlist_matches_scheme_host_and_port():
    async def round_trip():
        origins = ("http://localhost:5173", "http://127.0.0.1:3000", "https://speech.example")
        app = create_app(fake_worker([]), allow_origins=origins)
        async with TestClient(TestServer(app)) as client:
            for rejected in ("https://localhost:5173", "http://localhost:5174", "http://localhost:5173/"):
                with pytest.raises(WSServerHandshakeError) as exc:
                    await client.ws_connect("/ws/live", origin=rejected)
                assert exc.value.status == 403
            for allowed in (*origins, "https://speech.example:443", str(client.make_url("/").origin())):
                async with client.ws_connect("/ws/live", origin=allowed) as ws:
                    await ws.send_bytes(pack_json(direction="en2zh"))
                    assert unpack_json(await ws.receive_bytes())["event"] == "ready"
                    await ws.send_bytes(EOS)
                    assert unpack_json(await ws.receive_bytes())["event"] == "done"
                await wait_for_idle(client)

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))


def test_websocket_same_origin_uses_effective_port_and_ignores_untrusted_forwarding():
    async def round_trip():
        async with TestClient(TestServer(create_app(fake_worker([])))) as client:
            # Preserve the public Host while connecting to a loopback test endpoint.
            headers = {"Host": "speech.example", "X-Forwarded-Proto": "https"}
            for rejected in ("https://speech.example", "http://speech.example:443", "http://other.example"):
                with pytest.raises(WSServerHandshakeError) as exc:
                    await client.ws_connect("/ws/live", origin=rejected, headers=headers)
                assert exc.value.status == 403
            async with client.ws_connect("/ws/live", origin="http://speech.example:80", headers=headers) as ws:
                await ws.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await ws.receive_bytes())["event"] == "ready"
                await ws.send_bytes(EOS)
                assert unpack_json(await ws.receive_bytes())["event"] == "done"
            await wait_for_idle(client)

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))


def test_websocket_same_origin_uses_trusted_proxy_scheme():
    async def round_trip():
        app = create_app(fake_worker([]), trusted_proxies=("127.0.0.1",))
        async with TestClient(TestServer(app)) as client:
            headers = {"Host": "speech.example:443", "X-Forwarded-Proto": "https"}
            for rejected in ("http://speech.example:443", "https://speech.example:444"):
                with pytest.raises(WSServerHandshakeError) as exc:
                    await client.ws_connect("/ws/live", origin=rejected, headers=headers)
                assert exc.value.status == 403
            async with client.ws_connect("/ws/live", origin="https://speech.example", headers=headers) as ws:
                await ws.send_bytes(pack_json(direction="en2zh"))
                assert unpack_json(await ws.receive_bytes())["event"] == "ready"
                await ws.send_bytes(EOS)
                assert unpack_json(await ws.receive_bytes())["event"] == "done"
            await wait_for_idle(client)
            headers["X-Forwarded-Proto"] = "https, http"
            with pytest.raises(WSServerHandshakeError) as exc:
                await client.ws_connect("/ws/live", origin="https://speech.example", headers=headers)
            assert exc.value.status == 403

    asyncio.run(asyncio.wait_for(round_trip(), timeout=5))
