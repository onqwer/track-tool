"""테스트용 가짜 분리 모델: 주파수 대역으로만 나눈다(실제 AI 아님, 다운로드 없음).
실제 모델처럼 서로 겹치는 트랙(kick ⊂ drums, strings = guitar)과 소리가 거의 없는 트랙(flute)도 내놓는다."""
import torch

BANDS = {"bass": (0, 100), "guitar": (100, 380), "vocal": (380, 600), "drums": (600, 23000)}


class FakeModel:
    names = ["bass", "drums", "flute", "guitar", "kick", "strings", "vocal"]

    def separate_chunk(self, wav):
        spec = torch.fft.rfft(wav)
        hz = torch.fft.rfftfreq(wav.shape[-1], 1 / 44100)
        cut = lambda lo, hi: torch.fft.irfft(spec * ((hz >= lo) & (hz < hi)), n=wav.shape[-1])  # noqa: E731
        t = {k: cut(*b) for k, b in BANDS.items()}
        t.update(kick=cut(600, 2000), strings=t["guitar"], flute=t["vocal"] * 1e-3)
        return torch.stack([t[n] for n in self.names])
