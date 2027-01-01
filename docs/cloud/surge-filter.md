# PR 22에서 모른다고 한 것: Surge XT 필터 자르는 값이 소리에 반영되지 않는 까닭 (2027-01-01 11:32 KST, 클라우드)

**까닭(유력): Surge XT의 기본 패치들은 필터 1·2의 종류가 "Off"다.** 종류가 꺼져 있으면 자르는 값(`a_filter_1_cutoff`)을 바꿔도 소리가 그대로다. 하이패스(장면 출력 단의 HP)·옥타브·볼륨은 필터와 따로라 반영된다. PC에서 본 것과 맞는다.

## 근거
- Surge 저장소(surge-synthesizer/surge, 얕게 받음)의 `resources/data/patches_factory/Templates/Init Saw.fxp` 안 XML: `a_filter1_type 0`, `a_filter2_type 0`, `a_filter1_cutoff 3.0`, `a_fb_config 7`.
- 같은 폴더의 Init 패치 12개 가운데 11개가 필터 1·2 모두 종류 0이다. Init Karplus-Strong만 필터 1이 8이다.
- 종류 번호 0의 뜻: sst-filters `include/sst/filters/FilterConfiguration.h`에 `fut_none = 0, /**< Off */`, 이름 표에도 `"Off"`로 적혀 있다.
- 확인하지 못한 것: pedalboard로 새로 띄운 Surge XT가 어느 패치(Init Saw인지)로 시작하는지. 클라우드에는 Surge를 깔지 않았다.

## PC에서 확인하는 법 (한 줄씩)
1. 띄운 직후 `plugin.a_filter_1_type`을 읽는다. "Off"이면 위 까닭이 맞다.
2. `plugin.parameters["a_filter_1_type"].valid_values`로 고를 수 있는 이름을 본다(예: "Lowpass - 12 dB"). 이름은 sst-filters의 이름 표를 따른다.
3. 종류를 로우패스로 먼저 넣은 뒤 cutoff를 바꿔 소리가 달라지는지 본다.

톤 맞추기에 필터를 쓰려면 앱이 필터를 켜는 값(`a_filter_1_type`)을 cutoff보다 먼저 넣어야 한다. 그리고 PR 22의 "바꾼 매개변수를 다음 연주 전에 되돌리기"에도 종류가 함께 들어가야 한다.
