"""Speak the sentences of the reference recordings with Windows voices.

python scripts/protocol/speak.py            speak the sentences that have no file yet
python scripts/protocol/speak.py NAME ...   speak these again

protocol/recordings/sound/NAME.wav  one sentence, 16 kHz, one channel, no silence around it
protocol/recordings/sound/words.json  every sentence word by word, with the time each word begins
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

SOUND = Path(__file__).resolve().parents[2] / "protocol/recordings/sound"
WORDS = SOUND / "words.json"
RATE = 16_000
AUDIBLE = 100
KOREAN = "Microsoft Heami Desktop"
ENGLISH = "Microsoft Zira Desktop"
SENTENCES = {
    "ko-hello": (KOREAN, "안녕하세요 만나서 반갑습니다"),
    "ko-game": (KOREAN, "오늘 저녁에 같이 게임할래요"),
    "ko-thanks": (KOREAN, "도와줘서 정말 고마워요"),
    "ko-long": (
        KOREAN,
        "지난 주말에 친구들이랑 바다에 갔는데 바람이 너무 많이 불어서 모자가 멀리 날아가 버렸고 "
        "우리는 한참 동안 모래사장을 뛰어다니면서 그 모자를 찾아야 했어요",
    ),
    "en-hello": (ENGLISH, "hello it is nice to meet you"),
    "en-world": (ENGLISH, "let us visit another world together"),
    "en-music": (ENGLISH, "the music in here is really good"),
    "en-long": (
        ENGLISH,
        "yesterday we walked through the old town and somebody was playing the piano in the middle "
        "of the square so we stayed there and listened until it was completely dark",
    ),
}
SPEAK = """
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.SelectVoice('{voice}')
$form = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
$voice.SetOutputToWaveFile('{spoken}', $form)
$said = [IO.File]::ReadAllText('{said}', [Text.Encoding]::UTF8)
Register-ObjectEvent $voice SpeakProgress -SourceIdentifier word | Out-Null
$voice.Speak($said)
$voice.Dispose()
Get-Event -SourceIdentifier word | ForEach-Object {{
    $word = $_.SourceEventArgs
    "$([int]$word.AudioPosition.TotalMilliseconds) $($word.CharacterPosition)"
}}
[Environment]::Exit(0)
"""


def speak(name: str) -> list[list[object]]:
    voice, sentence = SENTENCES[name]
    with tempfile.TemporaryDirectory() as folder:
        said, spoken = Path(folder, "said.txt"), Path(folder, "spoken.wav")
        said.write_text(sentence, encoding="utf-8")
        script = SPEAK.format(voice=voice, said=said, spoken=spoken)
        answer = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        with wave.open(str(spoken)) as file:
            samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    audible = np.flatnonzero(np.abs(samples.astype(np.int32)) > AUDIBLE)
    first, last = audible[0], audible[-1] + 1
    with wave.open(str(SOUND / f"{name}.wav"), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(samples[first:last].tobytes())
    told = {}
    for line in answer.split("\n"):
        if line.strip():
            at, position = map(int, line.split())
            told[position] = max(0, at - round(first * 1000 / RATE))
    words, position = [], 0
    for word in sentence.split(" "):
        words.append([word, told[position]])
        position += len(word) + 1
    return words


def main() -> None:
    SOUND.mkdir(exist_ok=True)
    known = json.loads(WORDS.read_text(encoding="utf-8")) if WORDS.is_file() else {}
    for name in sys.argv[1:] or [name for name in SENTENCES if name not in known]:
        known[name] = speak(name)
    lines = [
        f" {json.dumps(name)}: {json.dumps(known[name], ensure_ascii=False)}" for name in SENTENCES
    ]
    WORDS.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
