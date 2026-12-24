"""Audio file storage on local disk."""

from __future__ import annotations

import wave
from pathlib import Path

ALLOWED_AUDIO_EXTS = {
    ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac",
    ".webm", ".mp4", ".mkv", ".mov",
}


class Storage:
    def __init__(self, data_dir: str | Path):
        self.root = Path(data_dir)
        self.audio_dir = self.root / "audio"
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.live_chunk_dir = self.root / "live_chunks"
        self.live_chunk_dir.mkdir(parents=True, exist_ok=True)

    def audio_path(self, task_id: int, ext: str) -> Path:
        return self.audio_dir / f"{task_id}{ext}"

    def live_chunk_path(self, session_id: int, seq: int) -> Path:
        return self.live_chunk_dir / f"s{session_id}_{seq:06d}.wav"

    def merge_live_audio(self, chunk_paths: list[Path], dest: Path) -> float | None:
        """Concatenate exact 16kHz mono PCM WAV chunks into one final WAV.

        Returns the merged duration in seconds (None when no readable chunk).
        """
        params = None
        total_frames = 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(dest), "wb") as out:
            for path in chunk_paths:
                if not path.exists():
                    continue
                try:
                    with wave.open(str(path), "rb") as src:
                        if params is None:
                            params = src.getparams()
                            out.setparams(params)
                        elif (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (
                            params.nchannels, params.sampwidth, params.framerate
                        ):
                            continue
                        frames = src.readframes(src.getnframes())
                        out.writeframes(frames)
                        total_frames += src.getnframes()
                except (wave.Error, OSError):
                    continue
        if params is None or total_frames == 0:
            dest.unlink(missing_ok=True)
            return None
        return total_frames / float(params.framerate)
