"""VoxNexus-ASR-en-24M 어댑터 (sherpa-onnx OfflineRecognizer, full-context FP32 ONNX `offline/`, CPU, 영어 전용).

디코딩은 모델 카드 권장값(modified_beam_search, max_active_paths=4, blank_penalty=0, 4 threads).
full-context 인코더는 길이에 따라 메모리가 늘어나므로 30s 고정창으로 잘라 이어 붙인다.
"""

import numpy as np

from .base import SttEngine

_REVISION = "4e25a9508c73841d9cf364dc3e807095a3cc2410"
_CHUNK_SECONDS = 30.0


class VoxNexusAsrEngine(SttEngine):
    name = "voxnexus-asr"
    model_id = "voxnexusai/VoxNexus-ASR-en-24M-v1"

    def load(self) -> None:
        import sherpa_onnx
        from huggingface_hub import snapshot_download

        d = snapshot_download(self.model_id, revision=_REVISION, allow_patterns=["offline/*"]) + "/offline"
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            tokens=f"{d}/tokens.txt", encoder=f"{d}/encoder.onnx", decoder=f"{d}/decoder.onnx",
            joiner=f"{d}/joiner.onnx", sample_rate=16000, feature_dim=80, num_threads=4, provider="cpu",
            decoding_method="modified_beam_search", max_active_paths=4, blank_penalty=0.0,
        )

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str:
        step = int(_CHUNK_SECONDS * sr)
        parts = []
        for i in range(0, len(audio), step):
            chunk = audio[i : i + step]
            if len(chunk) < sr // 10:
                continue
            s = self._rec.create_stream()
            s.accept_waveform(sr, chunk)
            self._rec.decode_stream(s)
            parts.append(s.result.text.strip())
        return " ".join(p for p in parts if p)
