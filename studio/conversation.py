"""One local conversation per avatar and language, with half-duplex audio."""

import http.client
import json
import os
import queue
import re
import socket
import threading
import time
from collections import deque
from contextlib import closing
from itertools import chain

from .recognition import listen, recognizer
from .speech import Animator, Speech, resample
from .voice_match import LANGUAGES, audition

DEFAULT_MODEL = "qwen3-vl:2b-instruct"


def sentences(tokens):
    """Start synthesis at sentence boundaries while the next tokens accumulate."""
    text = ""
    for token in tokens:
        text += token
        while True:
            cut = re.search(r"[.!?](?:\s+|$)|[。？！؟।]|\n+", text)
            if cut and cut.end() <= 170:
                end = cut.end()
            elif len(text) > 170:
                end = max(text.rfind(" ", 80, 170), 0) or 160
            else:
                break
            phrase, text = text[:end].strip(), text[end:]
            if phrase:
                yield phrase
    if text.strip():
        yield text.strip()


def reply(connection, model, lang, history, text, cancel=None):
    if "cloud" in model.lower():
        raise ValueError("Choose an installed local Ollama model.")
    system = (
        f"You are a conversational virtual avatar. Always answer in {LANGUAGES[lang][0]}. "
        "Speak naturally in one or two short sentences. Plain speech only, no markdown, "
        "stage directions or emoji. Never claim to be the person whose likeness you use."
    )
    request = {
        "model": model,
        "stream": True,
        "messages": [
            {"role": "system", "content": system},
            *history,
            {"role": "user", "content": text},
        ],
        "options": {"num_predict": 128, "num_ctx": 4096},
    }
    try:
        if cancel is not None:
            if cancel.is_set():
                return
            connection.connect()
            if cancel.is_set():
                return
        connection.request(
            "POST", "/api/chat", json.dumps(request).encode(), {"Content-Type": "application/json"}
        )
        with connection.getresponse() as response:
            if response.status == 404:
                raise RuntimeError(f"Install the reply model with ollama pull {model}")
            if response.status != 200:
                raise RuntimeError(
                    f"Ollama returned HTTP {response.status}. Check the local model."
                )
            for line in response:
                item = json.loads(line)
                if item.get("error"):
                    raise RuntimeError(item["error"])
                yield item.get("message", {}).get("content", "")
                if item.get("done"):
                    return
            raise RuntimeError("Ollama stopped before finishing the reply.")
    except OSError as error:
        raise RuntimeError("Start Ollama on this computer and retry.") from error


def phrases(model, lang, history, question, cancel):
    """An interrupted Windows socket read can outlive the turn. Never wait for it."""
    results = queue.SimpleQueue()
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=45)

    def generate():
        try:
            with closing(conn):
                tokens = reply(conn, model, lang, history, question, cancel)
                for phrase in sentences(tokens):
                    if cancel.is_set():
                        break
                    results.put(phrase)
        except Exception as exc:  # noqa: BLE001 - forward failures to the session thread
            results.put(exc)
        finally:
            results.put(None)

    threading.Thread(target=generate, daemon=True, name="Local reply").start()
    try:
        while not cancel.is_set():
            try:
                item = results.get(timeout=0.04)
            except queue.Empty:
                continue
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        # Each turn owns its queue and socket. Late tokens cannot reach a
        # subsequent turn, even if the OS delays cancellation until timeout.
        sock = conn.sock
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Player:
    """Queue phrases as they are synthesized. Drive the rig from the actual DAC clock."""

    def __init__(self, cancel):
        import sounddevice as sd

        self.cancel = cancel
        self.rate = int(sd.query_devices(kind="output")["default_samplerate"])
        self.clips = deque()
        self.offset = 0
        self.clock = ()
        self.stream = sd.OutputStream(
            samplerate=self.rate,
            channels=1,
            dtype="float32",
            blocksize=round(self.rate * 0.02),
            callback=self.fill,
        )

    def enqueue(self, clip):
        self.clips.append((clip, resample(clip.samples, clip.rate, self.rate)))

    def fill(self, out, count, timing, status):
        out.fill(0)
        if not self.clips or self.cancel.is_set():
            return
        clip, audio = self.clips[0]
        start = (
            time.perf_counter()
            + timing.outputBufferDacTime
            - timing.currentTime
            - self.offset / self.rate
        )
        # A queued phrase can reach the sound card before the previous one
        # is audible. Keep that previous deadline until the new phrase starts.
        recent = self.clock[-2:] if self.offset == 0 else self.clock[:-1]
        self.clock = (*recent, (clip, start))
        n = min(count, len(audio) - self.offset)
        out[:n, 0] = audio[self.offset : self.offset + n]
        self.offset += n
        if self.offset == len(audio):
            self.clips.popleft()
            self.offset = 0

    def pose(self, now):
        if not self.cancel.is_set():
            for clip, start in reversed(self.clock):
                if start <= now < start + len(clip.samples) / clip.rate:
                    return clip, now - start
        return None

    def drain(self, cancel):
        while self.clips and not cancel.wait(0.015):
            if not self.stream.active:
                raise RuntimeError("Playback stopped. Check the Windows output device.")
        if not cancel.is_set():
            self.stream.stop()

    def close(self):
        self.stream.close()


class Session(threading.Thread):
    """Own all speech models, microphone and reply history away from the UI."""

    def __init__(self, avatar, lang):
        super().__init__(name="Conversation")
        self.avatar = avatar
        self.lang = lang
        self.model = os.environ.get("FACE_STUDIO_OLLAMA_MODEL", DEFAULT_MODEL)
        self.events = queue.SimpleQueue()
        self.pending = queue.SimpleQueue()
        self.mic = threading.Event()
        self.stopped = threading.Event()
        self.cancel = threading.Event()
        self.history = []
        self.state = ""
        self.player = self.recognition = None

    def emit(self, key, value):
        self.events.put((key, value))

    def status(self, message):
        if self.state != message:
            self.state = message
            self.emit("status", message)

    def interrupt(self):
        self.cancel.set()

    def stop(self):
        self.stopped.set()
        self.mic.clear()
        self.interrupt()

    def send(self, text):
        self.pending.put(text)
        self.interrupt()

    def question(self, cancel):
        if not self.pending.empty():
            return self.pending.get()
        if not self.mic.is_set():
            self.status("Ready")
            cancel.wait(0.05)
            return None
        if self.recognition is None:
            self.status("Loading TinyASR")
            self.recognition = recognizer(self.lang)
        if cancel.is_set() or not self.mic.is_set():
            return None
        try:
            text = listen(self, cancel)
        finally:
            self.emit("partial", "")
        if cancel.is_set() or not self.mic.is_set():
            return None
        return text

    def answer(self, question, cancel):
        self.emit("user", question)
        self.status("Thinking")
        with closing(
            phrases(self.model, self.lang, self.history.copy(), question, cancel)
        ) as response:
            first = next(response, None)
            if cancel.is_set():
                return
            if not first:
                raise RuntimeError("The reply was empty. Please retry.")
            answer = self.speak(chain((first,), response), cancel)
        if answer and not cancel.is_set():
            self.history.extend(
                (
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                )
            )
            self.history = self.history[-12:]
            cancel.wait(0.2)  # Let the room go quiet before reopening the microphone.

    def speak(self, response, cancel):
        # Wait for real speech before acquiring the output device. A canceled
        # request or missing Ollama model should never open an audio stream.
        phrases = []
        with closing(Player(cancel)) as player:
            self.player = player
            for phrase in response:
                if cancel.is_set():
                    return
                clip = self.speech.synthesize(phrase, self.voice)
                if cancel.is_set():
                    return
                self.emit("reply" if not phrases else "more", phrase)
                player.enqueue(clip)
                if not phrases:
                    player.stream.start()
                    self.status("Speaking")
                phrases.append(phrase)
            player.drain(cancel)
        return " ".join(phrases)

    def run(self):
        try:
            self.status("Loading avatar")
            animator = Animator(self.avatar)
            if self.stopped.is_set():
                return
            self.emit("animator", animator)
            self.status("Loading Gradium Phonon")
            self.speech = Speech(self.lang)
            if self.stopped.is_set():
                return
            match = audition(
                self.avatar, animator.head, self.speech, self.lang, self.status, self.stopped
            )
            if self.stopped.is_set():
                return
            self.voice = match.name
            self.emit("voice", (match, self.speech.model))
        except Exception as exc:  # noqa: BLE001 - report native model failures to the UI
            self.emit("failed", str(exc) or type(exc).__name__)
            return
        while not self.stopped.is_set():
            self.cancel = cancel = threading.Event()
            if self.stopped.is_set():
                break
            try:
                question = self.question(cancel)
                if question and not cancel.is_set():
                    self.answer(question, cancel)
            except Exception as exc:  # noqa: BLE001 - isolate audio and local server errors per turn
                if not cancel.is_set():
                    self.mic.clear()
                    self.emit("error", str(exc) or type(exc).__name__)
            finally:
                self.player = None
        if self.recognition is not None:
            self.recognition.close()
