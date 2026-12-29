"""Cohere Transcribe 2 어댑터 (CohereLabs/cohere-transcribe-2.0, transformers>=5.27).

모델 카드 권장 방식 그대로: 전체 오디오를 프로세서에 넘기면 35s 초과분을 조용한 지점에서
자동 분할(겹침 5s)하고 `audio_chunk_index` 로 다시 이어 붙인다. greedy, transcript_mode=verbatim(기본).
"""

import numpy as np

from .base import SttEngine


class CohereTranscribeEngine(SttEngine):
    name = "cohere-transcribe"
    model_id = "CohereLabs/cohere-transcribe-2.0"

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        dev = "cuda:0" if str(self.device).startswith("cuda") else "cpu"
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id, device_map=dev, dtype=torch.bfloat16,
            use_kernels=False,  # Hub 커널(kernels-community) 자동 다운로드·실행 끔: liger 커널은 triton(Windows 없음) 필요
        ).eval()

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str:
        import torch

        inputs = self._processor.apply_transcription_request(audio, language=self.language)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)
        index = inputs["audio_chunk_index"]
        with torch.inference_mode():
            outputs = self._model.generate(**inputs)
        return self._processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=index)[0].strip()
