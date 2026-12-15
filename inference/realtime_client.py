"""Replay a 16 kHz mono PCM16 WAV at 1x and save the 24 kHz translation."""
import argparse
import asyncio
from pathlib import Path
import sys
import wave

import aiohttp

from .realtime_protocol import EOS, IN_RATE, OUT_RATE, PCM, WRITE_THRESHOLDS, pack_json, unpack_json


async def send_audio(ws, source, stop_sending):
    loop = asyncio.get_running_loop()
    deadline = loop.time()
    while not stop_sending.is_set() and (pcm := source.readframes(IN_RATE // 10)):
        deadline += len(pcm) / (2 * IN_RATE)
        try:
            async with asyncio.timeout_at(deadline):
                await stop_sending.wait()
        except TimeoutError:
            if not stop_sending.is_set():
                await ws.send_bytes(PCM + pcm)
        else:
            return
    if not stop_sending.is_set():
        await ws.send_bytes(EOS)


async def receive_frame(ws, *, timeout=None):
    frame = await ws.receive(timeout=timeout)
    if frame.type != aiohttp.WSMsgType.BINARY:
        raise RuntimeError("server closed the connection before completing the live session")
    return frame.data


async def receive_translation(ws, target, stop_sending):
    async for frame in ws:
        if frame.type != aiohttp.WSMsgType.BINARY:
            raise RuntimeError("unexpected WebSocket response")
        payload = frame.data
        if payload[:1] == PCM:
            target.writeframesraw(payload[1:])
            continue
        event = unpack_json(payload)
        if event.get("ok") is False:
            raise RuntimeError(event["error"])
        if event["event"] == "text":
            print(event["text"], flush=True)
        if event["event"] == "limit":
            stop_sending.set()
        if event["event"] == "done":
            return event["final"]
    raise RuntimeError("server closed the connection without sending done")


async def translate(url, direction, source, output):
    async with aiohttp.ClientSession() as client:
        async with client.ws_connect(url, heartbeat=30) as ws:
            await ws.send_bytes(pack_json(direction=direction))
            ready = unpack_json(await receive_frame(ws, timeout=20))
            if ready.get("ok") is False:
                raise RuntimeError(ready["error"])
            if (ready.get("event"), ready.get("in_sample_rate"), ready.get("out_sample_rate")) != (
                "ready", IN_RATE, OUT_RATE
            ):
                raise RuntimeError("server returned an incompatible ready event")
            with wave.open(str(output), "wb") as target:
                target.setparams((1, 2, OUT_RATE, 0, "NONE", "not compressed"))
                stop_sending = asyncio.Event()
                sender = asyncio.create_task(send_audio(ws, source, stop_sending))
                receiver = asyncio.create_task(receive_translation(ws, target, stop_sending))
                try:
                    completed, _ = await asyncio.wait(
                        (sender, receiver), return_when=asyncio.FIRST_COMPLETED
                    )
                    if receiver in completed:
                        final = receiver.result()
                        stop_sending.set()
                        # The server has finished. Let any in-flight frame finish too.
                        await asyncio.gather(sender, return_exceptions=True)
                        return final
                    sender.result()
                    return await receiver
                finally:
                    for task in (sender, receiver):
                        task.cancel()
                    await asyncio.gather(sender, receiver, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/live")
    parser.add_argument("--direction", choices=sorted(WRITE_THRESHOLDS), required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.audio.resolve() == args.output.resolve() or (
        args.output.exists() and args.audio.exists() and args.audio.samefile(args.output)
    ):
        parser.error("input and output must be different files")
    try:
        with wave.open(str(args.audio), "rb") as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, IN_RATE):
                raise ValueError("input must be a mono 16 kHz PCM16 WAV")
            final = asyncio.run(translate(args.url, args.direction, source, args.output))
        if final.get("limit_reached"):
            print(final["limit_message"], file=sys.stderr)
        if final["stop"] == "no_speech":
            print("No speech detected.", file=sys.stderr)
    except (aiohttp.ClientError, OSError, RuntimeError, ValueError, wave.Error, EOFError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
