# Nest Mini 2 offline simulator

From a checkout with the Linux requirements installed, run:

```sh
.venv/bin/python tools/nest_mini_simulator.py --mode local
.venv/bin/python tools/nest_mini_simulator.py --mode cloud
.venv/bin/python tools/nest_mini_simulator.py --mode realtime
.venv/bin/python tools/nest_mini_simulator.py --mode cloud "Turn the lamp on" "Turn it off" "Stop"
```

The first argument after the options is a wake request. Each subsequent phrase
is a follow-up. The default script switches a simulated lamp on and off, then
ends the conversation. Pass an empty string to simulate silence. Use an end
command only at the end of a script. The default command language is English.
The simulated home understands a small English vocabulary, independent of the
language selected for local stop commands.

Each JSON line reports the turn, frame count, terminal marker, delivery status,
mock calls, lamp state, dialogue history size and simulated reply. Expect two
submitted replies and a quiet end with empty history. Submission only means
that a frame reached the in-memory output.

The simulator runs the native turn handler, memory, audio formatting and
reply encoding. Synthetic waveforms stand in for microphone input and speech.
Transcription, voice activity detection, AI replies, Home Assistant and the
network are simulated. Cloud mode exercises both OpenAI adapters with a mock
client. Realtime mode feeds scripted events into the Realtime parser. No key,
speaker, model weights or network access are required. Run as a standalone
process because mocks temporarily replace process-wide objects.

This is an application-level simulator. It cannot verify firmware compatibility,
wake word detection, recognition accuracy, acoustic echo, interruption, network
latency or physical playback. It does not emulate firmware 564706.
