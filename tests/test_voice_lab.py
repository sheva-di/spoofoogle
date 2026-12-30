"""Offline regression tests for provider settings and the simulated speaker."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nest_mini_simulator import SimulatedSpeaker
from speaker_settings import save, settings
from speech_preferences import audio_setting, validate


class VoiceSettingsTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "app"
            root.mkdir()
            values = dict(audio_stt="openai", audio_stt_model="gpt-4o-mini-transcribe",
                          audio_tts="local", audio_tts_voice="nova",
                          audio_tts_model="tts-1", audio_realtime="openai",
                          audio_realtime_model="gpt-realtime-mini", audio_realtime_voice="sage")
            save(root, "all", {"speech": values})
            stored = settings(root, "all")["speech"]
            self.assertEqual({k: stored[k] for k in values}, values)

    def test_reject_invalid_settings(self):
        for bad in [{"audio_tts": True}, {"audio_stt_model": "unsupported"},
                    {"audio_realtime": "enabled"}, {"audio_realtime_voice": "invalid"},
                    {"audio_tts_model": "tts-1", "audio_tts_voice": "coral"}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad)

    @patch.dict(os.environ, {"SPOOFOOGLE_STT": "openai"})
    def test_explicit_local_wins(self):
        self.assertEqual(audio_setting(validate({}), "stt"), "openai")
        self.assertEqual(audio_setting(validate({"audio_stt": "local"}), "stt"), "local")


class SimulatorTests(unittest.TestCase):
    def test_conversation(self):
        for mode in ("local", "cloud", "realtime"):
            with self.subTest(mode=mode):
                speaker = SimulatedSpeaker(mode)
                first = speaker.turn("Turn the lamp on")
                self.assertTrue(first["lamp_on"])
                self.assertEqual(first["mock_stt"], mode == "cloud")
                self.assertEqual(first["mock_tts"], mode == "cloud")
                second = speaker.turn("Turn it off", followup=True)
                self.assertEqual(second["history_pairs"], 2)
                self.assertFalse(second["lamp_on"])
                last = speaker.turn("Stop", followup=True)
                self.assertEqual(last["delivery"], "quiet_end")
                self.assertEqual(last["history_pairs"], 0)
                for turn in (first, second, last):
                    self.assertTrue(turn["terminal"])

    def test_silence(self):
        speaker = SimulatedSpeaker("cloud")
        self.assertFalse(speaker.turn("")["mock_stt"])
        with self.assertRaises(ValueError):
            speaker.turn("Turn it on", followup=True)
