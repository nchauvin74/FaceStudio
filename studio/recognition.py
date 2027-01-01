"""Local streaming dictation with Telegram's TinyASR and its bundled Silero detector."""

from pytinyasr import Commit, EndOfTurn, Model, Partial, Replace, join_words

from .assets import MODELS
from .speech import resample

RATE = 16000


def recognizer(language):
    # The pinned binding maps each language to its official TelegramMessenger
    # pack, verifies compressed and unpacked hashes, and reuses the local files.
    return Model.from_pretrained(language, cache_dir=MODELS / "tinyasr", threads=4)


class Utterance:
    """TinyASR revises tentative words and commits complete segments at pauses."""

    def __init__(self):
        self.words = []
        self.partial = ()
        self.start = None
        self.deadline = None
        self.samples = 0

    def update(self, events, samples):
        self.samples += samples
        now = self.samples / RATE
        for event in events:
            if isinstance(event, Partial):
                self.partial = event.open + event.tail
                if self.partial:
                    self.deadline = None
            elif isinstance(event, (Commit, Replace)):
                if isinstance(event, Replace):
                    self.words.clear()
                self.words.extend(event.words)
                self.partial = ()
                # Count the silence already observed when a commit arrives
                # without a pause event, especially on a delayed decoder.
                if self.deadline is None and self.words and now - self.words[-1].end >= 0.35:
                    self.deadline = self.words[-1].end + 0.8
            elif isinstance(event, EndOfTurn):
                # Allow longer for a mid-sentence hesitation. Use audio time,
                # so a busy renderer cannot cause an early turn boundary.
                self.deadline = now + (0.35 if event.probability > 0.5 else 1.05)
        if self.start is None and (self.words or self.partial):
            self.start = now
        return self.start is not None and (
            now - self.start >= 23 or (self.deadline is not None and now >= self.deadline)
        )

    @property
    def preview(self):
        return join_words((*self.words, *self.partial)).strip()


def listen(session, cancel):
    """Keep the model between turns, but discard the stream on mute or input loss."""
    import sounddevice as sd

    rate = int(sd.query_devices(kind="input")["default_samplerate"])
    size = round(rate * 0.128)
    with sd.InputStream(samplerate=rate, channels=1, dtype="float32", blocksize=size) as mic:
        while session.mic.is_set() and not cancel.is_set():
            with session.recognition.stream(session.lang, beam=4) as stream:
                turn = Utterance()
                preview = ""
                session.status("Listening")
                while session.mic.is_set() and not cancel.is_set():
                    data, overflow = mic.read(size)
                    if overflow:
                        # Never join words from either side of missing audio.
                        session.emit("partial", "")
                        break
                    block = resample(data, rate, RATE)
                    done = turn.update(stream.push(block), len(block))
                    text = turn.preview
                    if text != preview:
                        preview = text
                        session.status("Hearing you" if text else "Listening")
                        session.emit("partial", preview)
                    if done:
                        session.status("Transcribing")
                        turn.update(stream.finish(), 0)
                        return join_words(turn.words).strip()
    return None
