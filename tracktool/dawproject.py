"""DAWproject(.dawproject) 내보내기 — Bitwig·PreSonus가 공개한 DAW 간 프로젝트 교환 형식(MIT).
Bitwig Studio, Studio One, Cubase 14 이상 등이 연다.

담기는 것: 트랙별 오디오(WAV 24비트), BPM·박자, 트랙별 볼륨·팬·뮤트·솔로, 음표 분석 결과(MIDI 노트 트랙).
구간 자르기·페이드·피치·템포 변경은 오디오에 미리 적용해서 넣는다. 볼륨·팬은 DAW에서 고칠 수 있게
오디오에 굽지 않고 채널 값으로 넣는다."""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np

from . import __version__
from .audio_io import save_audio
from .edit import EditOptions, Session, apply_edit

COLORS = {"vocals": "#e5484d", "drums": "#f5a623", "bass": "#3b82f6", "other": "#8b5cf6",
          "guitar": "#10b981", "piano": "#ec4899", "keys": "#ec4899", "percussion": "#f97316", "bowed_strings": "#14b8a6",
          "wind": "#eab308", "ukulele": "#22c55e"}
VOL_MAX = 4.0  # 선형 배율 4.0 = +12 dB


def fit_notes(notes, opt: EditOptions) -> list[tuple[float, float, int, float]]:
    """음표를 내보내는 소리에 맞춘다: 구간 밖은 빼고, 시작을 0초로 당기고, 템포·피치를 반영한다."""
    out = []
    for s, e, p, v in notes:
        s, e = s - opt.start_sec, e - opt.start_sec
        if opt.end_sec and opt.end_sec > 0:
            e = min(e, opt.end_sec - opt.start_sec)
        if e > max(s, 0):
            out.append((max(s, 0.0) / opt.tempo, e / opt.tempo, int(round(p + opt.semitones)), float(v)))
    return out


class _Ids:
    def __init__(self):
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return f"id{self.n}"


def _channel(parent, ids, role, dest=None, gain_db=0.0, pan=0.0, mute=False, solo=False):
    attrs = {"audioChannels": "2", "role": role, "solo": str(bool(solo)).lower(), "id": ids()}
    if dest:
        attrs["destination"] = dest
    ch = ET.SubElement(parent, "Channel", attrs)
    ET.SubElement(ch, "Mute", {"value": str(bool(mute)).lower(), "id": ids(), "name": "Mute"})
    ET.SubElement(ch, "Pan", {"max": "1.0", "min": "0.0", "unit": "normalized",
                              "value": f"{(float(pan) + 1) / 2:.4f}", "id": ids(), "name": "Pan"})
    vol = min(VOL_MAX, 10 ** (float(gain_db) / 20))
    ET.SubElement(ch, "Volume", {"max": f"{VOL_MAX}", "min": "0.0", "unit": "linear",
                                 "value": f"{vol:.6f}", "id": ids(), "name": "Volume"})
    return ch


def export_dawproject(session: Session, out_path: str | Path, opt: EditOptions | None = None,
                      bpm: float | None = None, notes: dict[str, list] | None = None,
                      title: str = "TrackTool export", names: dict[str, str] | None = None, colors: dict[str, str] | None = None, meter: int = 4) -> Path:
    """notes: {트랙이름: [(시작초, 끝초, MIDI번호, 세기0~1), ...]} — 음표 분석을 한 트랙만."""
    opt = opt or EditOptions()
    label, color = lambda k: (names or {}).get(k, k), lambda k: (colors or {}).get(k) or COLORS.get(k, "#888888")  # noqa: E731
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays, sr = session.load()
    raw_opt = EditOptions(**{**opt.__dict__, "normalize": False})
    ids = _Ids()

    proj = ET.Element("Project", {"version": "1.0"})
    ET.SubElement(proj, "Application", {"name": "TrackTool", "version": __version__})
    tr = ET.SubElement(proj, "Transport")
    tempo = float(bpm) * float(opt.tempo) if bpm else 120.0
    ET.SubElement(tr, "Tempo", {"max": "999.0", "min": "20.0", "unit": "bpm", "value": f"{tempo:.3f}",
                                "id": ids(), "name": "Tempo"})
    ET.SubElement(tr, "TimeSignature", {"denominator": "4", "numerator": str(meter), "id": ids()})
    struct = ET.SubElement(proj, "Structure")

    master_track_id = ids()
    master = ET.Element("Track", {"contentType": "audio notes", "loaded": "true", "id": master_track_id,
                                  "name": "Master"})
    master_ch = _channel(master, ids, "master")
    master_id = master_ch.get("id")

    audio_files: dict[str, bytes] = {}
    lanes_spec = []  # (track_id, kind, payload)
    tmp_dir = out_path.parent / (out_path.stem + "_tmp")
    tmp_dir.mkdir(exist_ok=True)
    for name in session.stems:
        s = session.settings[name]
        a = apply_edit(arrays[name], sr, raw_opt, final=False)
        wav = tmp_dir / f"{name}.wav"
        save_audio(a, sr, wav, "wav")
        audio_files[f"audio/{name}.wav"] = wav.read_bytes()
        tid = ids()
        t = ET.SubElement(struct, "Track", {"contentType": "audio", "loaded": "true", "id": tid,
                                            "name": label(name), "color": color(name)})
        _channel(t, ids, "regular", master_id, s.gain_db, s.pan, s.mute, s.solo)
        lanes_spec.append((tid, "audio", (f"audio/{name}.wav", a.shape[1] / sr)))

    for name, ns in (notes or {}).items():
        shifted = [(s, e - s, p, v) for s, e, p, v in fit_notes(ns, opt)]
        if not shifted:
            continue
        tid = ids()
        t = ET.SubElement(struct, "Track", {"contentType": "notes", "loaded": "true", "id": tid,
                                            "name": f"{label(name)} (MIDI)", "color": color(name)})
        _channel(t, ids, "regular", master_id)
        lanes_spec.append((tid, "notes", shifted))

    struct.append(master)

    arr = ET.SubElement(proj, "Arrangement", {"id": ids()})
    lanes = ET.SubElement(arr, "Lanes", {"timeUnit": "seconds", "id": ids()})
    for tid, kind, payload in lanes_spec:
        ln = ET.SubElement(lanes, "Lanes", {"track": tid, "id": ids()})
        clips = ET.SubElement(ln, "Clips", {"id": ids()})
        if kind == "audio":
            path, dur = payload
            clip = ET.SubElement(clips, "Clip", {"time": "0.0", "duration": f"{dur:.6f}", "playStart": "0.0",
                                                 "name": Path(path).stem})
            au = ET.SubElement(clip, "Audio", {"algorithm": "raw", "channels": "2", "duration": f"{dur:.6f}",
                                               "sampleRate": str(sr), "id": ids()})
            ET.SubElement(au, "File", {"path": path})
        else:
            end = max(st + d for st, d, _, _ in payload)
            clip = ET.SubElement(clips, "Clip", {"time": "0.0", "duration": f"{end:.6f}", "playStart": "0.0"})
            nt = ET.SubElement(clip, "Notes", {"id": ids()})
            for st, d, p, v in payload:
                ET.SubElement(nt, "Note", {"time": f"{st:.6f}", "duration": f"{d:.6f}", "channel": "0",
                                           "key": str(min(127, max(0, p))), "vel": f"{min(1.0, max(0.0, v)):.3f}",
                                           "rel": "0.5"})

    meta = ET.Element("MetaData")
    ET.SubElement(meta, "Title").text = title
    ET.SubElement(meta, "Comment").text = "TrackTool(오픈소스)로 분리·편집한 트랙"

    def xml_bytes(el):
        ET.indent(el)
        return b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + ET.tostring(el, encoding="utf-8")

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.xml", xml_bytes(proj))
        z.writestr("metadata.xml", xml_bytes(meta))
        for p, data in audio_files.items():
            z.writestr(p, data)
    for f in tmp_dir.iterdir():
        f.unlink()
    tmp_dir.rmdir()
    return out_path


def check_dawproject(path: str | Path) -> list[str]:
    """구조 점검: 필수 요소, id 중복, 트랙·채널 참조, 파일 존재. 문제 목록(빈 목록이면 통과)."""
    problems = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        for req in ("project.xml", "metadata.xml"):
            if req not in names:
                problems.append(f"{req} 없음")
        root = ET.fromstring(z.read("project.xml"))
    if root.tag != "Project" or root.get("version") != "1.0":
        problems.append("최상위가 Project version=1.0 이 아님")
    order = [c.tag for c in root]
    expected = ["Application", "Transport", "Structure", "Arrangement"]
    if [t for t in order if t in expected] != expected:
        problems.append(f"요소 순서 이상: {order}")
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    if len(ids) != len(set(ids)):
        problems.append("id 중복")
    idset = set(ids)
    tracks = {e.get("id") for e in root.iter("Track")}
    for e in root.iter("Channel"):
        d = e.get("destination")
        if d and d not in idset:
            problems.append(f"채널 출력 대상 {d} 없음")
        for child in ("Mute", "Pan", "Volume"):
            if e.find(child) is None:
                problems.append(f"채널 {e.get('id')}에 {child} 없음")
    for ln in root.iter("Lanes"):
        if ln.get("track") and ln.get("track") not in tracks:
            problems.append(f"레인이 없는 트랙 {ln.get('track')}을 가리킴")
    for f in root.iter("File"):
        if f.get("path") not in names:
            problems.append(f"오디오 파일 {f.get('path')} 없음")
    for n in root.iter("Note"):
        k = int(n.get("key"))
        if not 0 <= k <= 127 or float(n.get("duration")) <= 0:
            problems.append("잘못된 음표 값")
            break
    return problems
