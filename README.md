<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/title_dark.svg"><img src="docs/art/title_light.svg" alt="카드 한 장만 골라 주세요. 그 카드로 깨 보겠습니다." width="860"></picture>
</p>
<p align="center">
  <a href="docs/DECKS.md#제압"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_dominate_dark.svg"><img src="docs/art/card_dominate_light.svg" alt="제압" width="128"></picture></a>
  <a href="docs/DECKS.md#바리케이드"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_barricade_dark.svg"><img src="docs/art/card_barricade_light.svg" alt="바리케이드" width="128"></picture></a>
  <a href="docs/DECKS.md#무감각"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_feel_no_pain_dark.svg"><img src="docs/art/card_feel_no_pain_light.svg" alt="무감각" width="128"></picture></a>
  <a href="docs/DECKS.md#악마의-형상"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_demon_form_dark.svg"><img src="docs/art/card_demon_form_light.svg" alt="악마의 형상" width="128"></picture></a>
  <a href="docs/DECKS.md#파열"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_rupture_dark.svg"><img src="docs/art/card_rupture_light.svg" alt="파열" width="128"></picture></a>
  <a href="docs/DECKS.md#완벽한-타격"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/card_perfected_strike_dark.svg"><img src="docs/art/card_perfected_strike_light.svg" alt="완벽한 타격" width="128"></picture></a>
</p>

# sts2-rl-agent

슬레이 더 스파이어 2를 플레이하는 강화학습 AI입니다. 아이언클래드로 승천 10을 돌고, 지금은 세 판 중 두 판꼴로 3막까지 클리어합니다. [English](README.en.md)

시작하기 전에 키카드를 한 장 정해 줄 수 있습니다. 파열을 고르면 파열을 구해서 쓰려고 하고, 바리케이드를 고르면 바리케이드를 노립니다. 카드를 공짜로 주지는 않습니다. 보상이나 상점에 나와야 집을 수 있고, 언제 집을지는 AI가 상황을 보고 정합니다.

목표는 고른 카드를 중심으로 덱을 짜서 클리어하는 것입니다. 지금은 그 카드를 구해서 쓰는 것까지 되고, 시너지가 좋은 카드를 같이 모으는 건 다음 목표입니다. 그래서 먼저 어떤 카드끼리 잘 맞는지부터 정리했습니다. 위의 카드를 누르면 덱별 설명으로 이동합니다.

학습된 모델 파일은 공개하지 않아서 이 저장소만으로 바로 플레이시켜 볼 수는 없습니다.

## 키카드별 시너지

| 키카드 | 운영 방법 | 시너지가 가장 좋은 카드 | 시너지 점수 | 승률 (없을 때 → 있을 때) |
|---|---|---|---|---|
| [제압](docs/DECKS.md#제압) | 취약을 최대한 쌓고 나서 쓰기 | 제물 | +2.8 | 49% → 54% |
| [바리케이드](docs/DECKS.md#바리케이드) | 깔고 나서 방어도 계속 쌓기 | 연쇄 | +3.8 | 58% → 64% |
| [무감각](docs/DECKS.md#무감각) | 카드를 소멸시키면서 방어하기 | 화력 증폭 | +7.9 | 49% → 61% |
| [악마의 형상](docs/DECKS.md#악마의-형상) | 깔고 나서 오래 버티기 | 요지부동 | +3.6 | 56% → 64% |
| [파열](docs/DECKS.md#파열) | 핏빛 망토 깔고 매 턴 힘 쌓기 | 핏빛 망토 | +10.4 | 45% → 61% |
| [완벽한 타격](docs/DECKS.md#완벽한-타격) | 초반에 강하게 밀기, 타격은 적당히만 | 지옥검무 | +7.5 | 48% → 52% |

시너지 점수는 그 카드를 넣었을 때 이 덱의 승률이 다른 덱보다 얼마나 더 오르는지를 나타냅니다. 어느 덱에 넣어도 좋은 카드 말고, 이 덱이라서 특히 좋은 카드를 찾으려고 만든 점수입니다. AI가 학습하면서 3막 보스까지 간 43만 판을 집계했습니다.

예를 들어 제압은 적에게 걸린 취약만큼 힘을 얻는 카드라 취약을 많이 쌓을수록 좋습니다. 강타 말고도 취약 카드가 서너 장은 필요하고, 한 장도 없으면 제압이 없는 덱보다 승률이 낮았습니다. 제압과 시너지가 좋은 카드와 유물은 아래와 같습니다.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/deck_dominate_dark.svg"><img src="docs/art/deck_dominate_light.svg" alt="제압과 시너지가 좋은 카드와 유물, 취약 카드 수에 따른 승률" width="860"></picture>

학습 중에는 일부러 엉뚱한 선택도 섞어서 플레이하기 때문에 여기 나온 승률은 실제 실력보다 낮습니다. 그리고 실험을 따로 한 게 아니라 플레이 기록을 집계한 것이라, 꼭 그 카드 덕분에 이겼다고 볼 수는 없습니다. 덱별 운영법과 피해야 할 유물은 [덱 가이드](docs/DECKS.md)에 정리했습니다.

## 현재 성적

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/art/curve_dark.svg"><img src="docs/art/curve_light.svg" alt="학습 스텝에 따른 승률. 3억 6,500만 스텝에서 34.7%, 4억 4,000만에서 49.3%, 6억 1,500만에서 67.6%" width="860"></picture>

항상 같은 4,800판으로 테스트합니다. 12월 29일 기준으로 3,245판을 클리어해서 승률은 67.6%입니다. 게임 버전은 v0.115.0이고, 키카드를 정하지 않았을 때의 결과입니다.

여기에 탐색을 붙이면 더 올라갑니다. 선택하기 전에 게임을 복사해서 몇 수 앞까지 미리 플레이해 보는 방식입니다. 4억 4천만 스텝 모델로 600판을 돌렸을 때 승률이 48.2%에서 63.7%로 올랐습니다. 최신 모델로는 아직 테스트하지 않았습니다.

참고로 [Spire Codex](https://spire-codex.com/stats)에 집계된 유저들의 아이언클래드 승천 10 승률은 14.3%입니다. 공개된 다른 AI 중에서는 [AlphaDefect](https://arxiv.org/abs/2611.31076)가 아이언클래드로 67.9%(탐색을 쓰면 73.1%), [SpireNet](https://arxiv.org/abs/2612.14299)이 91.9%를 기록했습니다. 게임 버전은 조금씩 다릅니다.

학습은 PC 한 대(Ryzen 9 7950X, RTX 4080 SUPER)로 돌리고 있고 12월 30일 오후에 끝날 예정입니다. 끝나면 한 번도 쓰지 않은 시드로 다시 측정해서 숫자를 업데이트하겠습니다. 그동안의 과정과 실패한 실험은 [개발 기록](docs/REPORT.md)에 있습니다.

## 작동 방식

게임 규칙을 새로 구현하지 않고, 화면 없이 게임을 돌려 주는 [sts2-cli](https://github.com/wuhao21/sts2-cli)로 실제 게임 코드를 그대로 실행합니다. 모델은 손패, 덱, 적, 유물, 포션, 지도를 읽고 가능한 선택지마다 점수를 매깁니다. 파라미터 1,150만 개짜리 트랜스포머이고 PPO로 학습합니다.

플레이어가 볼 수 없는 정보는 AI에게도 주지 않습니다. 뽑을 카드 순서나 아직 정해지지 않은 랜덤 결과 같은 것들입니다. 적의 행동 패턴은 알려 줍니다. 사람도 몇 판 하다 보면 외우게 되는 정보라서요. 탐색할 때도 모르는 부분은 새로 섞은 게임으로 플레이해 봅니다.

모델 구조는 [ENTITY_PIPELINE.md](docs/ENTITY_PIPELINE.md)에, 엔진에서 고친 부분은 [GAME_BACKEND.md](docs/GAME_BACKEND.md)에 있습니다(영어).

## 실행 방법

Windows와 Git Bash 기준입니다. 스팀판 슬레이 더 스파이어 2 v0.115.0, Python 3.12, .NET 9 이상 SDK가 필요하고, 학습까지 하려면 NVIDIA GPU도 있어야 합니다.

```bash
git clone https://github.com/vvsuby/sts2-rl-agent && cd sts2-rl-agent
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cu132
.venv/Scripts/python -m pip install -e . --no-deps
PYTHON=$PWD/.venv/Scripts/python.exe scripts/setup_sts2_cli.sh   # 엔진을 빌드하고 설정할 환경 변수를 출력합니다
export STS2_CLI_DIR=...  STS2_DOTNET=...  PYTHONUTF8=1
.venv/Scripts/python -m pytest -q tests/test_game_backend.py tests/test_entity_policy.py
```

```
sts2_env/game/   엔진 연결, 환경, 모델, 탐색
scripts/         학습, 평가, 점검 스크립트
patches/         sts2-cli 수정 사항
configs/         보상 설정
docs/            문서와 실험 기록 (docs/legacy는 12월 이전 시뮬레이터 작업)
results/         평가 결과 원본
```

게임 파일, 디컴파일한 게임 코드, 다른 유저의 리플레이, 학습된 모델은 저장소에 포함하지 않습니다.

## 참고한 프로젝트

- [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent): 이 저장소의 출발점입니다. 라이선스 표기는 없습니다.
- [wuhao21/sts2-cli](https://github.com/wuhao21/sts2-cli) (MIT): 화면 없이 실행되는 게임 엔진
- [hmty-CHEN/AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public) (MIT): 몬스터 행동 규칙을 읽는 방법을 참고했습니다.
- [Spire Codex](https://spire-codex.com): 초기 학습에 쓴 유저 리플레이의 출처입니다. 리플레이를 재배포하지는 않습니다.
- 그림에 쓴 글씨체는 [나눔손글씨 펜](https://fonts.google.com/specimen/Nanum+Pen+Script)(SIL OFL)입니다.
- 코드와 문서, 그림 작업에 Claude의 도움을 받았습니다.

슬레이 더 스파이어 2의 저작권은 Mega Crit에 있습니다. 이 저장소는 연구와 공부 목적의 팬 프로젝트이며 Mega Crit과 관련이 없습니다.
