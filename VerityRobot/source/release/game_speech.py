"""Speak confirmed game prompts in Mandarin using Windows SAPI."""
from os import environ
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Event, Thread
from time import monotonic


SPEAK = """
$ErrorActionPreference = 'Stop'
$voice = New-Object -ComObject SAPI.SpVoice
$mandarin = $voice.GetVoices('Language=804')
if ($mandarin.Count -eq 0) { exit 1 }
$voice.Voice = $mandarin.Item(0)
[void]$voice.Speak($env:VERITY_GAME_PROMPT)
"""


def turn_prompt(black, intro=""):
    return intro + ("轮到黑方。" if black else "轮到红方。")


class GameSpeech:
    def __init__(self, cancelled):
        self.cancelled = cancelled
        self.stopped = Event()
        self.prompts = Queue()
        self.worker = Thread(target=self._run, name="game-speech", daemon=True)
        self.worker.start()

    def say(self, prompt):
        if not self.cancelled.is_set() and not self.stopped.is_set():
            self.prompts.put(prompt)

    def stop(self):
        self.stopped.set()
        self.finish()

    def finish(self):
        self.prompts.put(None)

    def _run(self):
        while not self.cancelled.is_set() and not self.stopped.is_set():
            try:
                prompt = self.prompts.get(timeout=.15)
            except Empty:
                continue
            if prompt is None:
                return
            try:
                if self._speak(prompt) != 0:
                    return
            except (OSError, subprocess.SubprocessError):
                return

    def _speak(self, prompt):
        powershell = Path(environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        env = dict(environ, VERITY_GAME_PROMPT=prompt)
        with subprocess.Popen(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command", SPEAK],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
        ) as speech:
            deadline = monotonic() + 15
            while speech.poll() is None:
                if self.stopped.wait(.1) or self.cancelled.is_set() or monotonic() >= deadline:
                    speech.kill()
                    break
        return speech.returncode
