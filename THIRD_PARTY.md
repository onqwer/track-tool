# 가져다 쓴 코드

`tracktool/mega.py`의 모델 구조는 아래 두 프로젝트의 코드를 옮긴 것이며, 둘 다 MIT License입니다.

- Music-Source-Separation-Training — Copyright (c) 2024 Roman Solovyev (ZFTurbo) — https://github.com/ZFTurbo/Music-Source-Separation-Training
- BS-RoFormer — Copyright (c) 2023 Phil Wang — https://github.com/lucidrains/BS-RoFormer

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

`tracktool/fission.py`의 모델 구조는 아래 프로젝트의 코드를 옮긴 것이며 MIT License입니다. 허락 문구는 위와 같습니다.

- Stem Fission — Copyright (c) Meta Platforms, Inc. and affiliates — https://github.com/facebookresearch/stem-fission
- PupuM2D(소리를 듣는 앞부분의 바탕) — Copyright (c) 2026 PupuM2D contributors — https://github.com/sizigi/PupuM2D

`tracktool/adtof.py`(드럼 타점 찾기)의 계산은 아래 프로젝트의 코드를 옮긴 것이다.

- ADTOF — Mickael Zehren, Marco Alunno, Paolo Bientinesi — https://github.com/MZehren/ADTOF — CC BY-NC-SA 4.0(비상업, 같은 조건으로). 구조와 가중치(Frame RNN, ADTOF 자료만으로 배운 판)
- ADTOF-pytorch — Xavier Riley — https://github.com/xavriley/ADTOF-pytorch (커밋 85c192e) — PyTorch로 옮긴 코드와 가중치. 저장소에 라이선스 파일이 없다. 트랙 툴은 개인용이라 원본의 조건 안에서 쓴다

`tracktool/game`(노래를 음표로 적기)은 아래 프로젝트에서 듣는 데 필요한 파일만 옮긴 것이며 MIT License입니다. 허락 문구는 `tracktool/game/LICENSE`에 있습니다.

- GAME — Copyright (c) 2026 Team OpenVPI — https://github.com/openvpi/GAME (1.0.0)

# 따로 받아 쓰는 것 (이 저장소에는 들어 있지 않음)

- ADTOF Frame RNN 가중치 (위의 두 프로젝트, CC BY-NC-SA 4.0, 3.6MB) — https://github.com/xavriley/ADTOF-pytorch 커밋 85c192e의 `src/adtof_pytorch/data/adtof_frame_rnn_pytorch_weights.pth`. 드럼 타점을 처음 찾을 때 `models`에 받고 크기와 SHA-256을 확인한다

- MuseScore_General.sf3 (S. Christian Collins 외, MIT) — https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/
- SheetSage2 (m-a-p, CC BY-NC 4.0, 비상업용, 0.23GB) — https://huggingface.co/m-a-p/SheetSage2 와 그 바탕 모델 MERT-v2-FullSong (m-a-p, CC BY-NC 4.0, 2.53GB) — https://huggingface.co/m-a-p/MERT-v2-FullSong . 화음 찾기(`tracktool/chord_ai.py`). 처음 쓸 때 모델과 그 코드를 `models/sheetsage2`에 받는다
- Beat This! (Institute of Computational Perception, JKU Linz, 코드 MIT) — https://github.com/CPJKU/beat_this (1.1.0). 박 찾기(`tracktool/beats.py`). 가중치 final0(81MB)은 https://huggingface.co/safe-models/beat-this-final0 커밋 39ec648에서 처음 쓸 때 `models/beat_this`에 받는다
- MuScriptor (Kyutai x Mirelo, 코드 MIT) — https://github.com/muscriptor/muscriptor (0.4.0). 음표 함께 듣기(`tracktool/notes_ai.py`). 가중치 large(CC BY-NC 4.0, 비상업용, 5.5GB)는 허락을 받아야 해서 앱이 받지 않고, 사용자가 https://huggingface.co/MuScriptor/muscriptor-large 에서 받아 `models/muscriptor`에 넣는다
- Stem Fission v1-Large 가중치 (Meta, MIT, 4.1GB) — https://huggingface.co/facebook/stem-fission . '최고 품질'로 처음 나눌 때 `models`에 받는다
- GAME 1.0 medium 가중치 (Team OpenVPI, MIT, 185MB) — https://github.com/openvpi/GAME/releases/tag/v1.0.0 . 노래의 음표를 처음 찾을 때 `models`에 받고 크기와 SHA-256을 확인한다(`tracktool/sing.py`)
- torchaudio (BSD-2-Clause) — https://github.com/pytorch/audio
- tinysoundfont-pybind (MIT)와 TinySoundFont (Bernhard Schelling, MIT) — https://github.com/nwhitehead/tinysoundfont-pybind
- Pedalboard (Spotify, GPLv3, 고를 때만) — https://github.com/spotify/pedalboard — `tracktool/pb.py`의 VST3 악기 연주. VST3 악기는 사용자가 따로 받는다

# 배우는 데 쓴 자료 (소리는 이 저장소에 들어 있지 않음)

- `tracktool/assets/mix.json`(믹스 진단의 기준)은 MUSDB18-HQ(https://zenodo.org/records/3338373, 교육·연구용) 학습용 100곡의 악기별 소리에서 잰 크기·음색의 백분위 숫자다. 소리는 들어 있지 않다.
- `tracktool/assets/attack.npz`(음표 시작 판정기)는 직접 만든 곡으로 배웠다. 악기는 MuseScore_General.sf3와 직접 만든 전자음이고, 함께 섞은 드럼·노래는 SiSEC18-MUS 7초 묶음(https://zenodo.org/records/3270814, 원자료 MUSDB18은 비상업·교육용)이다. 파일에는 판정 기준 숫자만 있고 소리는 없다.
