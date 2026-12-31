"""채점판의 규칙: 99%, 기능마다 95%, 꼭 통과, 사고 0, 잠금. python tests/test_parity_board.py"""
import csv
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "parity"))
import board as B  # noqa: E402

REAL = Path(B.__file__).resolve().parent


def make(n_feat=6) -> Path:
    d = Path(tempfile.mkdtemp())
    (d / "questions").mkdir()
    lines, rows = [], []
    for i in range(1, n_feat + 1):
        f = f"A{i:02d}"
        rows.append({"번호": f, "분야": "엔진", "기능": f, "판정": "정확"})
        lines.append(f"# {f}")
        for k, n in B.NEED.items():
            lines += [f"{k} 문항{j} => 기준 @a ^D" + (" !" if k == "R" and j == 0 else "") for j in range(n)]
    (d / "questions" / "A.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(d / "features.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return d


def fill(d: Path, fail=(), accident=()):
    with open(d / "results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(B.COLS)
        for items in B.load(d).values():
            for q in items:
                w.writerow([q["id"], "", "1", "", "불합격" if q["id"] in fail else "통과", "꺼짐" if q["id"] in accident else "", ""])


def verdict(d, ver="1"):
    return B.score(d, ver)[0]


def main():
    d = make()
    assert B.check(d) == [] and len(B.lock(d, "A")) == 6
    assert verdict(d)["점수"] == 0 and verdict(d)["판정"] == "미달"  # 안 재면 0점
    fill(d)
    assert verdict(d)["점수"] == 100 and verdict(d)["판정"] == "달성"
    fill(d, fail={"A01-S1"})  # 120개 중 1개: 99.2점, 기능은 95%
    assert verdict(d)["판정"] == "달성", verdict(d)
    fill(d, fail={"A01-S1", "A02-S1"})  # 98.3점
    assert verdict(d)["판정"] == "미달"
    fill(d, fail={"A01-R1"})  # 꼭 통과할 기준
    assert verdict(d)["꼭 통과 못 한 기능"] == 1 and verdict(d)["통과"] == 100 and verdict(d)["판정"] == "미달"
    fill(d, accident={"A03-X1"})
    assert verdict(d)["사고"] == 1 and verdict(d)["판정"] == "미달"
    big = make(20)
    B.lock(big, "A")
    fill(big, fail={"A01-S1", "A01-S2"})  # 99.5점이지만 한 기능이 90%
    assert verdict(big)["점수"] == 99.5 and verdict(big)["95% 안 되는 기능"] == 1 and verdict(big)["판정"] == "미달"
    q = big / "questions" / "A.txt"  # 참고 문항은 못 넘어도 점수에 영향이 없다
    q.write_text(q.read_text(encoding="utf-8") + "\n# A21\n" + "\n".join(
        f"{k} 문항{j} => 기준 @a ^D" + (" !" if k == "R" and j == 0 else "") for k, n in B.NEED.items() for j in range(n)) + "\nV 견줌 => 적음 @k ^L", encoding="utf-8")
    with open(big / "features.csv", "a", encoding="utf-8", newline="") as f:
        f.write("A21,엔진,A21,정확\n")
    B.lock(big, "A")
    fill(big, fail={"A21-V1"})
    assert verdict(big)["점수"] == 100 and verdict(big)["문항"] == 420 and verdict(big)["판정"] == "달성"

    # 같은 판에서 다시 재도 사고와 불합격은 지워지지 않는다
    B.add(d, "A03-X1", "통과", "값", "1", "시험", "")
    assert verdict(d)["사고"] == 1 and verdict(d)["통과"] == 119 and verdict(d)["판정"] == "미달"
    fill(d, fail={"A02-S1"})
    B.add(d, "A02-S1", "통과", "값", "1", "시험", "")
    assert verdict(d)["통과"] == 119
    B.add(d, "A04-S1", "통과", "값", "1", "시험", "꺼짐")  # 통과라고 적어도 사고가 있으면 통과가 아니다
    assert verdict(d)["통과"] == 118 and verdict(d)["사고"] == 1
    # 앞 판의 통과는 새 판으로 넘어오지 않는다
    assert verdict(d, "2")["통과"] == 0 and verdict(d, "2")["잰 문항"] == 0
    # 앞 판의 사고는 새 판에서 그 문항을 사고 없이 통과해야 풀린다
    for items in B.load(d).values():
        for q in items:
            if q["id"] != "A04-S1":
                B.add(d, q["id"], "통과", "값", "2", "시험", "")
    v = verdict(d, "2")
    assert v["점수"] == 99.2 and v["사고"] == 0 and v["다시 확인할 앞 사고"] == 1 and v["판정"] == "미달"
    B.add(d, "A04-S1", "통과", "값", "2", "시험", "")
    assert verdict(d, "2")["판정"] == "달성"
    # 잠근 뒤 고치면 들킴, 새 기능을 더하는 것은 됨
    p = d / "questions" / "A.txt"
    text = p.read_text(encoding="utf-8")
    p.write_text(text.replace("기준", "쉬운 기준", 1), encoding="utf-8")
    assert B.check(d) == ["A01: 잠근 뒤 문항이 바뀜"]
    p.write_text(text.replace("# A06", "# A07"), encoding="utf-8")
    assert "A06: 잠근 기능의 문항이 사라짐" in B.check(d)
    for x in (d, big):
        shutil.rmtree(x)

    assert B.check(REAL) == [], B.check(REAL)
    print("통과")


if __name__ == "__main__":
    main()
