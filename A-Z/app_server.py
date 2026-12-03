#!/usr/bin/env python3
"""
ISL glove voice app: a small web server on your laptop + a web page that shows what you sign and speaks it.

    pip install fastapi "uvicorn[standard]" pyserial torch groq
    python app_server.py --right-port COM10 --left-port COM12          # opens http://127.0.0.1:8000
    python app_server.py --host 0.0.0.0                                # also reachable from a phone on the same Wi-Fi

The page chooses the glove ports, connects, shows the A-Z model and the word model side by side, builds the
sentence (Groq/Gemini, see text_layer.py) and speaks it with the browser's own voice.
The gloves stay connected to the laptop (Bluetooth COM ports), so the laptop must run this program.

Models: --letters-dir results_seq (A-Z, from train_seq.py) and --words-dir results_words (word signs).
Either may be missing; the other then works alone.
"""

import argparse
import asyncio
import contextlib
import sys
import threading
import time
import webbrowser

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from app_core import Session, load_optional
from app_ui import INDEX_HTML
from text_layer import PROVIDERS, TextLayer


def list_ports():
    try:
        from serial.tools import list_ports as lp
        return [{"device": p.device, "description": p.description} for p in sorted(lp.comports(), key=lambda p: p.device)]
    except Exception:  # noqa: BLE001
        return []


def create_app(session, defaults):
    clients = set()

    async def pusher():
        while True:
            await asyncio.sleep(0.1)
            msgs = []
            while True:
                try:
                    msgs.append(session.events.get_nowait())
                except Exception:  # queue.Empty
                    break
            if not clients:
                continue
            msgs.insert(0, {"type": "state", **session.snapshot()})
            for ws in list(clients):
                try:
                    for m in msgs:
                        await ws.send_json(m)
                except Exception:  # noqa: BLE001
                    clients.discard(ws)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(pusher())
        yield
        task.cancel()
        session.disconnect()

    app = FastAPI(lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return INDEX_HTML

    @app.get("/api/ports")
    async def ports():
        return JSONResponse({"ports": list_ports(), **defaults})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        clients.add(ws)
        try:
            await ws.send_json({"type": "hello", "ports": list_ports(), **defaults})
            while True:
                msg = await ws.receive_json()
                cmd = msg.get("cmd")
                if cmd == "connect":
                    session.connect(msg.get("right"), msg.get("left"))
                elif cmd == "disconnect":
                    session.disconnect()
                elif cmd in ("clear", "backspace", "finish"):
                    session.command(cmd)
                elif cmd == "settings":
                    session.apply_settings(msg)
                elif cmd == "ports":
                    await ws.send_json({"type": "ports", "ports": list_ports()})
        except WebSocketDisconnect:
            pass
        except Exception:  # noqa: BLE001
            pass
        finally:
            clients.discard(ws)

    return app


def main():
    ap = argparse.ArgumentParser(description="ISL glove voice app")
    ap.add_argument("--right-port")
    ap.add_argument("--left-port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--wifi", action="store_true")
    ap.add_argument("--udp-port", type=int, default=4210)
    ap.add_argument("--mqtt", metavar="HOST")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-topic", default="isl-yash")
    ap.add_argument("--letters-dir", default="results_seq", help="A-Z model folder (train_seq.py)")
    ap.add_argument("--words-dir", default="results_words", help="word-sign model folder (train_seq.py)")
    ap.add_argument("--llm", default="auto", choices=PROVIDERS, help="free LLM for the sentence (see text_layer.py)")
    ap.add_argument("--llm-model", help="model name for that provider")
    ap.add_argument("--llm-key", help="API key (or set <PROVIDER>_API_KEY, e.g. GROQ_API_KEY)")
    ap.add_argument("--llm-url", help="chat-completions URL (only for --llm custom)")
    ap.add_argument("--letters-only", action="store_true", help="A-Z only: ignore the word model")
    ap.add_argument("--words-only", action="store_true", help="word signs only: ignore the A-Z model")
    ap.add_argument("--conf", type=float, default=0.75, help="how sure a held letter must be")
    ap.add_argument("--word-conf", type=float, default=0.8, help="how sure a word sign must be")
    ap.add_argument("--hold", type=float, default=0.4, help="seconds a letter is held before it is typed")
    ap.add_argument("--word-pause", type=float, default=2.0, help="relaxed seconds that add a space")
    ap.add_argument("--phrase-pause", type=float, default=3.0, help="relaxed seconds that end the phrase and speak it")
    ap.add_argument("--hop", type=int, default=2)
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--auto-connect", action="store_true", help="connect to --right-port/--left-port at start")
    args = ap.parse_args()

    letters = None if args.words_only else load_optional(args.letters_dir)
    words = None if args.letters_only else load_optional(args.words_dir)
    if not letters and not words:
        sys.exit(f"No model found in {args.letters_dir}/ or {args.words_dir}/. Run train_seq.py first.")
    for name, b, d in (("A-Z", letters, args.letters_dir), ("word", words, args.words_dir)):
        if b is None:
            continue
        mixed = [l for l in b["labels"] if (len(l) > 1) != (name == "word") and l not in ("REST", "NONE")]
        if mixed:
            sys.exit(f"The {name} model in {d}/ contains the wrong signs: {', '.join(mixed[:6])}...\n"
                     + ("It was probably overwritten by training on the word data. Retrain the A-Z model with:\n"
                        f"    py train_seq.py --csv isl_dataset.csv --out {d}" if name == "A-Z" else
                        "Retrain it with:  py train_seq.py --csv words_dataset.csv --negatives isl_dataset.csv --out " + d))
    if args.letters_only and not letters:
        sys.exit(f"No A-Z model in {args.letters_dir}/. Run train_seq.py first.")
    print(f"A-Z model: {'loaded (' + str(len(letters['labels'])) + ' classes)' if letters else 'NOT FOUND in ' + args.letters_dir}")
    print(f"Word model: {'loaded (' + str(len(words['labels'])) + ' classes)' if words else 'NOT FOUND in ' + args.words_dir}")
    import torch
    torch.set_num_threads(1)

    layer = TextLayer(args.llm, args.llm_model, args.llm_key, url=args.llm_url)
    print(f"Sentence builder: {layer.provider}")
    session = Session(args, letters, words, layer)
    defaults = {"right": args.right_port or "", "left": args.left_port or "", "cfg": session.cfg,
                "models": {"letters": bool(letters), "words": bool(words)}}
    app = create_app(session, defaults)

    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}"
    print(f"\nOpen {url}   (Ctrl+C to stop)")
    if args.host == "0.0.0.0":
        print("Also reachable from other devices on this Wi-Fi at http://<this laptop's IP>:%d" % args.port)
    if args.auto_connect and (args.right_port or args.left_port):
        threading.Timer(1.0, lambda: session.connect(args.right_port, args.left_port)).start()
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
