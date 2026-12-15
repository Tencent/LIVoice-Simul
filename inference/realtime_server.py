"""Serve single-GPU LIVoice-Simul inference over a binary WebSocket."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from ipaddress import ip_address, ip_network
import logging
import math
from types import SimpleNamespace
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from .realtime_protocol import EOS, IN_RATE, OUT_RATE, PCM, WRITE_THRESHOLDS, pack_json, unpack_json
from .realtime_runtime import CHUNK_MS, FADE_IN_MS, load_stream_factory
from .realtime_vad import SILENCE_RESET_SEC

LOGGER = logging.getLogger(__name__)
STATE = web.AppKey("live_state", SimpleNamespace)
MAX_FRAME_BYTES = 64 * 1024
DEFAULT_IDLE_TIMEOUT = 60.0
RESET_CONFIG = dict(silence_reset_sec=SILENCE_RESET_SEC, silence_reset_soft_eos=False,
                    silence_reset_fade_in_ms=FADE_IN_MS)
SEND_TIMEOUT = 15.0
DISCONNECTED = (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.CLOSED, WSMsgType.ERROR)


def _origin_key(value):
    """Validate a browser origin and normalize the scheme, host and effective port."""
    parts = urlsplit(value)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.port == 0
            or parts.netloc.endswith(":") or parts.username is not None or parts.path
            or any(char in "?#" or char.isspace() for char in value)):
        raise ValueError("expected an HTTP(S) origin such as http://localhost:5173")
    default_port = 443 if parts.scheme == "https" else 80
    return parts.scheme, parts.hostname, parts.port or default_port


def _request_origin(request, trusted_proxies):
    scheme = request.scheme
    forwarded = request.headers.getall("X-Forwarded-Proto", ())
    if forwarded and trusted_proxies and request.remote:
        peer = ip_address(request.remote)
        if any(peer in network for network in trusted_proxies):
            if len(forwarded) != 1 or forwarded[0] not in ("http", "https"):
                raise ValueError("expected a single HTTP(S) scheme from the trusted proxy")
            scheme = forwarded[0]
    return _origin_key(f"{scheme}://{request.host}")


def _check_duration(seconds, option):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{option} must be a finite positive number of seconds")


async def health(request):
    return web.json_response({
        "ready": True, "loaded_model": "LIVoice-Simul-4B", "max_sessions": 1,
        "available_streams": int(not request.app[STATE].busy),
        "max_sec": request.app[STATE].max_session_sec,
        **RESET_CONFIG,
    })


async def websocket(request):
    state = request.app[STATE]
    origin = request.headers.get("Origin")
    if origin is not None:
        try:
            key = _origin_key(origin)
            if key not in state.allow_origins and key != _request_origin(request, state.trusted_proxies):
                raise web.HTTPForbidden()
        except ValueError:
            raise web.HTTPForbidden() from None

    ws = web.WebSocketResponse(heartbeat=30, max_msg_size=MAX_FRAME_BYTES)
    await ws.prepare(request)

    async def control(**fields):
        async with asyncio.timeout(SEND_TIMEOUT):
            await ws.send_bytes(pack_json(**fields))

    async def error(message, **fields):
        try:
            await control(event="error", ok=False, error=message, **fields)
        except (ConnectionError, TimeoutError):
            LOGGER.info("live client stopped receiving control frames")

    async def close():
        try:
            async with asyncio.timeout(SEND_TIMEOUT):
                await ws.close()
        except TimeoutError:
            LOGGER.info("live client close timed out")

    try:
        async with asyncio.timeout(15):
            opening = await ws.receive(timeout=15)
        if opening.type != WSMsgType.BINARY:
            raise ValueError("first frame must contain the JSON session configuration")
        direction = unpack_json(opening.data).get("direction", "en2zh")
        if not isinstance(direction, str) or direction not in WRITE_THRESHOLDS:
            raise ValueError("unsupported translation direction")
    except (ValueError, TimeoutError) as exc:
        if not ws.closed:
            await error(str(exc) or "session configuration timed out")
            await close()
        return ws

    if state.busy:
        await error("worker is busy; retry after the active session ends")
        await close()
        return ws
    state.busy = True
    stream = None
    loop = asyncio.get_running_loop()
    deadline = math.inf if state.max_session_sec is None else loop.time() + state.max_session_sec

    def emit(packet):
        # Hand off socket I/O to the event loop with bounded backpressure.
        sent = asyncio.run_coroutine_threadsafe(ws.send_bytes(packet), loop)
        try:
            sent.result(timeout=SEND_TIMEOUT)
        except TimeoutError:
            sent.cancel()
            raise

    try:
        stream = await loop.run_in_executor(state.executor, state.make_stream, direction, emit)
        await control(
            event="ready", ok=True, in_sample_rate=IN_RATE, out_sample_rate=OUT_RATE,
            max_sec=state.max_session_sec,
            session_config=dict(direction=direction, chunk_ms=CHUNK_MS,
                                write_threshold=WRITE_THRESHOLDS[direction], **RESET_CONFIG),
        )
        limit_reached = loop.time() >= deadline
        while not limit_reached:
            now = loop.time()
            receive_deadline = min(now + state.idle_timeout, deadline)
            try:
                # aiohttp handles ping/pong inside receive(); control frames must not extend the deadline.
                async with asyncio.timeout_at(receive_deadline):
                    frame = await ws.receive(timeout=receive_deadline - now)
            except TimeoutError:
                if receive_deadline == deadline:
                    limit_reached = True
                    break
                await error(f"no audio or EOS frame received for {state.idle_timeout:g} seconds",
                            code="idle_timeout")
                return ws
            if frame.type in DISCONNECTED:
                return ws
            if loop.time() >= deadline:
                limit_reached = True
                break
            if frame.type != WSMsgType.BINARY:
                await error("expected a binary audio or EOS frame")
                return ws
            payload = frame.data
            if payload == EOS:
                break
            if payload[:1] != PCM or len(payload) < 3 or len(payload) % 2 == 0:
                await error("expected 0x01 followed by mono 16 kHz PCM16, or 0x03 for EOS")
                return ws
            await loop.run_in_executor(state.executor, stream.push, payload[1:])
            limit_reached = loop.time() >= deadline
        if limit_reached:
            message = f"Reached the {state.max_session_sec:g}-second live session limit"
            await control(event="limit", code="max_duration_reached", max_sec=state.max_session_sec,
                          message=message)
        final = await loop.run_in_executor(state.executor, stream.finish)
        if limit_reached:
            final.update(limit_reached=True, limit_message=message)
        await control(event="done", final=final)
    except (ConnectionError, TimeoutError):
        LOGGER.info("live client disconnected or stopped receiving output")
    except Exception:
        LOGGER.exception("live inference failed")
        if not ws.closed:
            await error("live inference failed")
    finally:
        try:
            if stream is not None:
                await loop.run_in_executor(state.executor, stream.close)
        finally:
            state.busy = False
            await close()
    return ws


def create_app(load_factory, *, idle_timeout=DEFAULT_IDLE_TIMEOUT, max_session_sec=None, allow_origins=(),
               trusted_proxies=()):
    _check_duration(idle_timeout, "--idle-timeout")
    if max_session_sec is not None:
        _check_duration(max_session_sec, "--max-session-sec")
    allowed = frozenset(_origin_key(origin) for origin in allow_origins)
    proxies = tuple(ip_network(proxy) for proxy in trusted_proxies)
    app = web.Application()

    async def worker(application):
        # Static CUDA graph buffers and the VAD share one worker and one session slot.
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="livoice")
        try:
            make_stream = await loop.run_in_executor(executor, load_factory)
            application[STATE] = SimpleNamespace(
                executor=executor, make_stream=make_stream, busy=False,
                idle_timeout=idle_timeout, max_session_sec=max_session_sec, allow_origins=allowed,
                trusted_proxies=proxies,
            )
            yield
        finally:
            await asyncio.to_thread(executor.shutdown)

    app.cleanup_ctx.append(worker)
    app.router.add_get("/healthz", health, allow_head=False)
    app.router.add_get("/ws/live", websocket, allow_head=False)
    app.router.add_get("/api/test/status", health, allow_head=False)
    app.router.add_get("/ws/test/live", websocket, allow_head=False)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="local directory of the merged 4B checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-speaker", action="store_true", help="disable source speaker embedding")
    parser.add_argument("--no-source-prompt", action="store_true", help="disable source acoustic prompting")
    parser.add_argument("--no-warmup", action="store_true", help="defer CUDA graph capture until the first session")
    parser.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT, metavar="SECONDS",
                        help="close a session after this many seconds without audio or EOS (default: %(default)gs)")
    parser.add_argument("--max-session-sec", type=float, metavar="SECONDS",
                        help="optional wall-clock session limit, with translation flushed at the limit")
    parser.add_argument("--allow-origin", action="append", default=[], metavar="ORIGIN",
                        help="allow an additional exact WebSocket origin (repeatable)")
    parser.add_argument("--trusted-proxy", action="append", default=[], metavar="IP_OR_CIDR",
                        help="trust X-Forwarded-Proto from this immediate proxy address (repeatable)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        app = create_app(
            lambda: load_stream_factory(args.model_dir, args.device, speaker=not args.no_speaker,
                                        source_prompt=not args.no_source_prompt, warmup=not args.no_warmup),
            idle_timeout=args.idle_timeout, max_session_sec=args.max_session_sec,
            allow_origins=args.allow_origin, trusted_proxies=args.trusted_proxy,
        )
    except ValueError as exc:
        parser.error(str(exc))
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
