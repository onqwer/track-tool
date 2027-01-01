# N5: 구간 편집이 조(keys)도 옮기기 (PR 49, 2027-01-01, 클라우드)

Before: PR 44가 넣은 구간마다의 조(`keys`)는 곡 전체를 자르거나 되풀이해도 옛 시각에 남았다. 앞 세 마디를 자르면 C장조 구간이 여전히 0~8초에 있고, 곡 전체의 조(`key`)도 편집 전 그대로였다.

After: 화음(`chords`, `easy`)과 같은 방법으로 `keys`도 옮긴다. `key`는 남은 구간에서 시간의 합이 가장 긴 조로 다시 고른다. 남은 조가 없으면 `key`와 `keys`를 빼서 악보가 예전처럼 음 분포로 조를 어림한다. `keys`가 없는 예전 노트는 그대로 열리고 편집해도 조가 생기지 않는다.

How: `tracktool/arrange.py`의 `_follow`에서 `("chords", "easy")`를 옮기는 곳에 `keys`를 넣고, 그 뒤 `score.key_fields`로 `key`를 다시 계산한다. 트랙 일부만 고치는 편집과 늘이기(`stretch_part`)는 화음도 옮기지 않으므로 그대로 둔다.

## 확인한 것 (클라우드, 리눅스)
- 새 시험 `test_keys_follow`(tests/test_arrange.py): 고치기 전 코드는 실패, 고친 뒤 통과. 자르기, 되풀이, 옮기기, 빈 마디, 네 번 되돌리기, `keys` 없는 예전 노트, 조가 모두 잘려 나간 경우.
- `test_arrange` 9개와 `test_model_key`, `test_notation`, `test_sections`, `test_chord_ai`, `test_qa_0230` 통과.

