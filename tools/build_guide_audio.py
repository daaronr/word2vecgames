"""Record the walkthrough's narration (web/guide/*.mp3) from tools/guide_script.json.

Uses Kokoro (voice af_heart) through mlx-audio on an Apple-silicon Mac, plus ffmpeg:

    python tools/build_guide_audio.py              # every clip in the script
    python tools/build_guide_audio.py compass      # just the ones named

Clips recorded before this file existed aren't in the script; add their text here to redo them.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from mlx_audio.tts.generate import generate_audio

ROOT = Path(__file__).resolve().parent.parent
script = json.loads((ROOT / "tools" / "guide_script.json").read_text(encoding="utf-8"))
names = sys.argv[1:] or list(script)
unknown = [n for n in names if n not in script]
if unknown:
    raise SystemExit(f"not in guide_script.json: {', '.join(unknown)}")

with tempfile.TemporaryDirectory() as tmp:
    for name in names:
        generate_audio(text=script[name], model="mlx-community/Kokoro-82M-bf16", voice="af_heart", speed=0.96,
                       lang_code="a", output_path=tmp, file_prefix=name, audio_format="wav", join_audio=True,
                       verbose=False, max_tokens=None)
        out = ROOT / "web" / "guide" / f"{name}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(Path(tmp) / f"{name}.wav"),
                        "-af", "loudnorm=I=-19:TP=-2", "-ar", "24000", "-ac", "1", "-b:a", "96k",
                        "-metadata", f"title=Word Bocce instructions {name}",
                        "-metadata", "artist=AI-generated narration", str(out)], check=True)
        print("wrote", out.relative_to(ROOT))
