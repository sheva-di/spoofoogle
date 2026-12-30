"""Offline application-level Nest Mini 2 simulator. No device or network access."""
import argparse
import base64
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import native_engine
from cast_offline_reference_sender import canonical_frame
from conversation_memory import ConversationMemory
from s3_offline import _grpc, _vi
from speech_languages import installation_preferences
from speech_preferences import validate


class SimulatedSpeaker:
    """Drive the native turn handler with synthetic PCM and scripted transcripts."""

    def __init__(self, mode="local", language="en"):
        if mode not in ("local", "cloud", "realtime"):
            raise ValueError("Unknown simulation mode")
        self.mode = mode
        self.lamp = False
        self.settings = validate({
            **installation_preferences(language),
            "audio_stt": "openai" if mode == "cloud" else "local",
            "audio_tts": "openai" if mode == "cloud" else "local",
            "audio_realtime": "openai" if mode == "realtime" else "off",
        })
        self.engine = native_engine.Engine.__new__(native_engine.Engine)
        self.engine.lock = threading.Lock()
        self.engine.model = Mock()
        self.engine.header = b"synthetic"
        self.engine._closed = False
        self.engine.memory = ConversationMemory(max_turns=4, idle_timeout=300)
        self.engine.speech_worker = SimpleNamespace(speak=self.local_voice, voice_id="mock")

    def local_voice(self, text_path, path):
        with wave.open(str(path), "wb") as target:
            target.setparams((1, 2, 24000, 0, "NONE", ""))
            target.writeframes(self.tone)

    def home(self, question):
        words = question.lower()
        if "lamp" in words or ("it" in words.split() and self.engine.memory.messages()):
            if "off" in words.split():
                self.lamp = False
            elif "on" in words.split() and not words.startswith("is "):
                self.lamp = True
            return "The lamp is on." if self.lamp else "The lamp is off."
        return "Simulated reply: " + question

    def reply(self, question, history, realtime=None, **kwargs):
        text = self.home(question)
        if realtime is None:
            return text
        # Exercise the actual Realtime event parser without opening a socket.
        socket = Mock()
        events = [
            {"type": "session.updated"},
            {"type": "response.output_audio.delta",
             "delta": base64.b64encode(self.tone).decode("ascii")},
            {"type": "response.output_audio_transcript.delta", "delta": text},
            {"type": "response.done", "response": {"status": "completed", "output": []}},
        ]
        socket.recv.side_effect = map(json.dumps, events)
        return realtime.exchange(socket, question, history)

    def turn(self, text, *, followup=False):
        if not followup:
            self.engine.memory.clear()
        if followup and not self.engine.memory.messages():
            raise ValueError("Wake the simulated speaker before a follow-up")
        self.tone = (3000 * np.sin(np.arange(4800) * (2*np.pi*440/24000))).astype("<i2").tobytes()
        pcm = np.sin(np.arange(16000) * (2*np.pi*220/16000)).astype("float32") * 0.1
        self.engine.model.transcribe.return_value = ([SimpleNamespace(text=text)], None)
        output = Mock(arbitration_context=None, acoustic_context=None, cancelled=lambda: False)
        frames = []
        output.sendall.side_effect = frames.append
        payload = b'\x0a\x04fake'
        request = canonical_frame(0, 3, _grpc(_vi((293101 << 3) | 2) + _vi(len(payload)) + payload))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "app"
            root.mkdir()
            (root / "speech_preferences.json").write_text(json.dumps(self.settings))
            with (patch.object(native_engine, "ROOT", root),
                  patch.object(native_engine, "metric") as metric,
                  patch.object(native_engine, "answer", self.reply),
                  patch.object(native_engine, "decode_flac", return_value=pcm),
                  patch.object(native_engine, "flac_headers", return_value=[0]),
                  patch.object(native_engine, "get_speech_timestamps",
                        return_value=[{"start": 0, "end": len(pcm)}] if text else []),
                  patch("openai_stt.credentials", return_value="simulation"),
                  patch("openai_tts.credentials", return_value="simulation"),
                  patch("openai.OpenAI") as client):
                audio = client.return_value.__enter__.return_value.audio
                audio.transcriptions.create.return_value.text = text
                audio.speech.create.return_value.content = self.tone
                handle = self.engine.continuation if followup else self.engine.question
                handle(request, output, 3, 0)
                report = metric.call_args.args[2]
                messages = self.engine.memory.messages()
                return {"mode": self.mode, "turn": "follow-up" if followup else "wake",
                        "delivery": report["delivery"], "frames": len(frames),
                        "terminal": bool(frames and frames[-1][3] == 1),
                        "mock_stt": audio.transcriptions.create.called,
                        "mock_tts": audio.speech.create.called,
                        "lamp_on": self.lamp, "history_pairs": len(messages)//2,
                        "reply": messages[-1]["content"] if messages and report["delivery"] == "submitted" else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["local", "cloud", "realtime"], default="local")
    parser.add_argument("--language", default="en", help="Local command language")
    parser.add_argument("utterances", nargs="*", help="Wake request followed by follow-ups")
    args = parser.parse_args()
    speaker = SimulatedSpeaker(args.mode, args.language)
    for index, text in enumerate(args.utterances or ["Turn the lamp on", "Turn it off", "Stop"]):
        print(json.dumps(speaker.turn(text, followup=index > 0)))
