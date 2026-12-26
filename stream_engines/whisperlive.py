"""collabora WhisperLive (pip `whisper-live`) faster_whisper backend, driven in-process.

Uses the real ServeClientFasterWhisper (buffering, same-output / last-segment finalization, VAD
inside transcribe) with a fake websocket; server defaults: send_last_n=10, no_speech_thresh=0.45,
clip_audio=False, same_output_threshold=10, use_vad=True (vad threshold 0.5), language en.
Only the server's background `speech_to_text` thread is replaced by the same loop body run
synchronously inside feed() (one iteration per chunk, skipped while the harness is behind
schedule, like the busy worker thread would be) so compute is visible to the harness.
chunk_ms = 256 (WhisperLive client's native 4096-sample chunk).
stable = completed segments, full = completed + in-progress segment. setting = model name,
e.g. "small", "large-v3-turbo". device cpu -> int8, cuda -> float16 (WhisperLive's own choice).
"""
import json
import os
import time

try:
    from .base import StreamEngine
except Exception:
    StreamEngine = object


class _FakeWS:
    def send(self, msg): pass
    def close(self): pass


class Engine(StreamEngine):
    name = "whisperlive"
    sample_rate = 16000
    chunk_ms = 256

    def __init__(self, device: str, setting: str):
        self.device, self.model = device, setting
        self.model_id = f"collabora/WhisperLive faster_whisper:{setting}"
        self.setting = f"{setting}, en, VAD0.5, same_out=10, int8" if device == "cpu" else \
            f"{setting}, en, VAD0.5, same_out=10, fp16"
        self.c = None

    def load(self):
        if self.device == "cpu":  # WhisperLive picks cuda whenever ctranslate2 sees a GPU
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        import glob, site  # ctranslate2 needs CUDA12 cublas/cudnn DLLs (pip nvidia-*-cu12 in this venv)
        for d in glob.glob(os.path.join(site.getsitepackages()[-1], "nvidia", "*", "bin")):
            os.add_dll_directory(d); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
        from whisper_live.backend import faster_whisper_backend as fb
        S = fb.ServeClientFasterWhisper
        if self.device == "cpu":  # WhisperLive's own auto-detect would pick the GPU; force its CPU branch
            fb.select_device_and_compute_type = lambda: ("cpu", "int8")

        class Quiet(S):
            def speech_to_text(self):  # loop is driven by Engine._step instead of a thread
                return
        self.S, self.Q = S, Quiet
        self.reset()

    def reset(self):
        if self.c is not None:
            self.c.exit = True
        self.c = self.Q(_FakeWS(), device=self.device, language="en", client_uid="bench", model=self.model,
                        use_vad=True, single_model=True, send_last_n_segments=10, no_speech_thresh=0.45,
                        clip_audio=False, same_output_threshold=10)
        self.t0 = None
        self.fed_s = 0.0

    def _step(self):
        c = self.c
        if c.frames_np is None:
            return
        data, dur = c.get_audio_chunk_for_processing()
        if dur < 1.0:
            return
        try:
            res = c.transcribe_audio(data.copy())
            if res is None or c.language is None:
                c.skip_audio(dur)
            else:
                c.handle_transcription_output(res, dur)
        except Exception as e:
            print("whisperlive step error:", e, flush=True)

    def _text(self, partial=True):
        c = self.c
        done = " ".join(s["text"].strip() for s in c.transcript if s["text"].strip())
        p = c.pending_segment["text"].strip() if partial and c.pending_segment else ""
        return done, (done + " " + p).strip()

    def feed(self, chunk):
        now = time.perf_counter()
        if self.t0 is None:
            self.t0 = now
        self.fed_s += len(chunk) / 16000
        self.c.add_frames(chunk)
        if now - self.t0 <= self.fed_s + 0.01:  # not behind schedule -> worker is free
            self._step()
        return self._text()

    def finish(self):
        self.c.finish_stream()
        return self._text(partial=False)[1]
