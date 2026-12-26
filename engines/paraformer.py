"""Paraformer 어댑터 (FunASR, 영어 전용 paraformer-en).

ModelScope iic/speech_paraformer-large-vad-punc_asr_nat-en-16k-common-vocab10020.
한국어 Paraformer 는 없다. 장형 오디오는 fsmn-vad 로 세그먼트하고 텍스트를 이어 붙인다.
영어 구두점 모델이 없어 punc 는 사용하지 않는다(채점이 구두점을 정규화).

주의: FunASR 1.3.9 에서 출력이 무작위 단어 나열(모델 예제 음성 포함)이라 측정 제외 (2026-12-26).
"""

import numpy as np

from .base import SttEngine


class ParaformerEngine(SttEngine):
    name = "Paraformer"
    model_id = "paraformer-en"  # iic/speech_paraformer-large-vad-punc_asr_nat-en-16k-common-vocab10020

    def load(self) -> None:
        from funasr import AutoModel

        self._model = AutoModel(
            model=self.model_id,
            trust_remote_code=False,
            disable_update=True,
            device=self.device,
            vad_model="fsmn-vad",
            vad_kwargs={"max_single_segment_time": 30000},
        )

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str:
        res = self._model.generate(input=audio, cache={}, disable_pbar=True)
        return " ".join(s.get("text", "").strip() for s in (res or []) if s.get("text")).strip()
