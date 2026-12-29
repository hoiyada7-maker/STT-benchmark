"""VoxNexus-ASR-en-24M streaming (sherpa-onnx, FP32 ONNX `onnx/`, CPU).

chunk_ms=960: 모델 카드가 0.96s 청크 스트리밍 export 로 명시. 디코딩은 카드 권장값
(modified_beam_search 4) — 가설이 바뀔 수 있어 stable=full 로 두고 하네스가 final latency 를 계산한다.
꼬리 무음 1.5s 는 카드의 EOF 권장값.
"""
import numpy as np

try:
    from .base import StreamEngine
except Exception:
    StreamEngine = object

_REPO_ID = "voxnexusai/VoxNexus-ASR-en-24M-v1"
_REVISION = "4e25a9508c73841d9cf364dc3e807095a3cc2410"


class Engine(StreamEngine):
    name = "voxnexus"
    model_id = _REPO_ID
    sample_rate = 16000
    chunk_ms = 960
    NUM_THREADS = 8  # sherpa-zipformer 어댑터와 동일

    def __init__(self, device: str = "cpu", setting: str = "chunk-0.96s"):
        self.device = "cpu"  # ponytail: CPU only (pip sherpa-onnx wheel has no CUDA)
        self.setting = "0.96s chunk"
        self._rec = self._s = None

    def load(self):
        import sherpa_onnx
        from huggingface_hub import snapshot_download
        d = snapshot_download(_REPO_ID, revision=_REVISION, allow_patterns=["onnx/*"]) + "/onnx"
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=f"{d}/tokens.txt", encoder=f"{d}/encoder.onnx", decoder=f"{d}/decoder.onnx",
            joiner=f"{d}/joiner.onnx", num_threads=self.NUM_THREADS, sample_rate=16000, feature_dim=80,
            enable_endpoint_detection=False, decoding_method="modified_beam_search", max_active_paths=4,
        )
        self.reset()

    def reset(self):
        self._s = self._rec.create_stream()

    def _text(self):
        while self._rec.is_ready(self._s):
            self._rec.decode_stream(self._s)
        return self._rec.get_result(self._s).strip()

    def feed(self, chunk):
        self._s.accept_waveform(16000, np.asarray(chunk, dtype=np.float32))
        t = self._text()
        return t, t

    def finish(self):
        self._s.accept_waveform(16000, np.zeros(24000, dtype=np.float32))
        self._s.input_finished()
        return self._text()
