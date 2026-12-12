# 핑크랩 펜듈럼으로 배우는 Sim-to-Real 강화학습 — 실습 파일

[English](README_en.md)

유튜브 강좌 「핑크랩 펜듈럼으로 배우는 Sim-to-Real 강화학습」(강좌 소개 + 5편)에서 쓰는 실습 파일입니다.
진자 하나를 Isaac Lab 에서 강화학습으로 세우고, 그 정책이 "실물 역할의 진자"에서 서지 못하는 까닭을 찾아 시뮬레이션을 고쳐 가는 과정을 따라 해 볼 수 있습니다.

- 핑크랩 펜듈럼(PL-Pendulum) 소개: https://pinklab.art/pendulum/
- 이 저장소의 진자 모델은 핑크랩 펜듈럼의 시뮬레이션 모델입니다.

## 들어 있는 것

| 폴더 | 내용 | 강좌 |
|---|---|---|
| `ko/pendulum_rl` | 진자로 첫 학습: 보상을 채우고 학습 · 평가 | 1 · 2편 |
| `ko/pendulum_sim2real` | Sim-to-Real: 기록 겹쳐 보기 · 마찰과 지연 재기 · 센서와 범위 · ONNX 내보내기 | 3 ~ 5편 |
| `en/…` | 같은 코드의 영어판(주석과 출력만 영어) | |

폴더마다 `README.txt` 에 파일 설명과 시작 명령이 있습니다.
고치는 파일은 `pendulum_rl` 에서는 `pendulum/my_reward.py`, `pendulum_sim2real` 에서는 `pendulum/my_gap.py` 하나씩입니다. 채운 모습은 `pendulum/answer/` 에 있습니다.

### 빨간 진자

`real/` 폴더의 스크립트는 **빨간 진자**를 띄웁니다. 빨간 진자는 지연 · 모터 가속 · 마찰 · 센서의 값을 숨겨 둔, 실물 역할의 진자입니다.
값이 든 `real/real_pendulum.pyc` 는 일부러 소스 없이 넣었습니다. 안을 들여다보지 않고, 놓아 보고 밀어 보면서 값을 알아내는 것이 이 강좌의 내용입니다.
이 파일은 Python 3.11(Isaac Sim 5.1 에 든 Python)용입니다.

## 실행 환경

강좌는 아래 환경에서 만들었습니다. 다른 버전에서는 확인하지 않았습니다.

- Ubuntu 24.04, NVIDIA GPU(RTX 5060 Ti 16GB), NVIDIA 드라이버
- Isaac Sim 5.1.0, Isaac Lab v2.3.2, 학습 라이브러리 rsl_rl(PPO)

## 설치

네 단계입니다: ① Isaac Sim → ② Isaac Lab → ③ 실습 파일 → ④ 확인. 강좌 1편에서 같은 순서로 설명합니다.

### 1. Isaac Sim 5.1.0

NVIDIA 가 올려 둔 압축 파일(8.8 GB)을 받아 `~/PinkLAB/isaacsim` 에 풉니다. 이미 다른 자리에 설치해 두었다면 이 단계는 건너뛰고, 2단계의 링크 경로만 그 자리로 바꾸면 됩니다.

```bash
sudo apt update
sudo apt install -y git wget unzip cmake build-essential

mkdir -p ~/PinkLAB/isaacsim && cd ~/PinkLAB/isaacsim
wget https://download.isaacsim.omniverse.nvidia.com/isaac-sim-standalone-5.1.0-linux-x86_64.zip
unzip isaac-sim-standalone-5.1.0-linux-x86_64.zip
```

- NVIDIA 그래픽 카드와 드라이버가 먼저 설치되어 있어야 합니다(`nvidia-smi` 로 확인).
- 요구 사양과 자세한 설치 방법은 NVIDIA 의 공식 문서에 있습니다: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_workstation.html

### 2. Isaac Lab v2.3.2

```bash
cd ~/PinkLAB
git clone -b v2.3.2 https://github.com/isaac-sim/IsaacLab.git

cd ~/PinkLAB/IsaacLab
ln -s ~/PinkLAB/isaacsim _isaac_sim                                      # Isaac Sim 과 연결
./isaaclab.sh -p -m pip install --no-build-isolation flatdict==4.0.1     # 먼저. 빼면 다음 줄이 실패할 수 있음
./isaaclab.sh --install none                                              # Isaac Lab 본체
./isaaclab.sh -p -m pip install -e "source/isaaclab_rl[skrl,rsl-rl]"      # 학습 라이브러리
./isaaclab.sh -p -m pip install onnxruntime                               # 5편(ONNX)에서만 필요
```

### 3. 실습 파일

실습 파일을 받아 제자리에 둡니다. 실습 폴더 하나가 저장소와 이름이 같아서, 저장소는 다른 이름으로 받습니다.

```bash
cd ~/PinkLAB
git clone https://github.com/PinkWink/pendulum_sim2real.git pendulum_files
cp -r pendulum_files/ko/pendulum_rl pendulum_files/ko/pendulum_sim2real ~/PinkLAB/
```

### 4. 확인

```bash
cd ~/PinkLAB/IsaacLab
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
```

`아직 채우지 않음` 이라는 줄이 나오면 준비가 끝난 것입니다. 그 빈칸(`my_reward.py`)은 2편에서 채웁니다.

## 시작

모든 명령은 `~/PinkLAB/IsaacLab` 에서 `./isaaclab.sh -p <파일>` 꼴로 실행합니다.

```bash
cd ~/PinkLAB/IsaacLab
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py        # 보상을 맞게 채웠는지
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py --headless    # 학습
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py                # 내 시뮬레이션에서 재생
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/real/run_on_real.py             # 빨간 진자에 올려 봄
```

## 편별 따라 하기

영상에서 입력하는 명령을 편마다 순서대로 모았습니다. 복사해서 붙여 넣으면 됩니다.

| 편 | 내용 | 명령 |
|---|---|---|
| 1편 | 강화학습은 무엇을 배우나 · 설치와 확인 | [guide/ko/ep1.md](guide/ko/ep1.md) |
| 2편 | 보상을 채우고 학습 · 정책 고르기 | [guide/ko/ep2.md](guide/ko/ep2.md) |
| 3편 | Reality Gap · 기록 겹쳐 보기 · 지연 | [guide/ko/ep3.md](guide/ko/ep3.md) |
| 4편 | 놓아 보기 · 밀어 보기로 값 재기 | [guide/ko/ep4.md](guide/ko/ep4.md) |
| 5편 | 센서와 Domain Randomization · ONNX | [guide/ko/ep5.md](guide/ko/ep5.md) |

## 강좌에서 나온 숫자

RTX 5060 Ti 16GB, seed 1 에서의 결과입니다. 다른 GPU · 다른 PC 에서는 달라질 수 있습니다.

| 단계 | 결과 |
|---|---|
| upright 항만 보상으로 주고 학습(300번) → 내 시뮬레이션 256대 | 0대 섬 |
| 에너지 항을 더하고 학습(600번) → 256대 | 256대 섬 · 평균 1.22초 |
| 그 정책을 빨간 진자에 20번 | 0번 섬 |
| 지연만 넣고 다시 학습(1000번) → 빨간 진자 | 0번 섬 |
| 놓아 보기(자유진동)로 맞춘 마찰 | 점성 2.00배 · 쿨롱 2.00배 |
| 밀어 보기(스텝 응답)로 맞춘 값 | 지연 40 ms · 가속 0.80배 |
| 잰 값을 넣고 학습(1000번) → 빨간 진자 | 18번 섬 |
| 범위 + 센서를 넣고 학습(2000번) → 빨간 진자 | 20번 섬 · 평균 1.73초 |
| ONNX 로 내보내 빨간 진자에 | 20번 섬 · 평균 1.73초 |

## 문의

제품과 교육 안내는 https://pinklab.art/pendulum/ 에 있습니다.

© PinkLAB. 이 저장소의 코드와 모델은 강좌를 따라 하는 용도로 공개합니다.

## 라이선스

- 코드(파이썬 · 셸 스크립트 · 설정 파일): MIT 라이선스 — [LICENSE](LICENSE)
- 펜듈럼 3D 모델(`*.usd`, `model/` 폴더): CC BY-NC 4.0 — [LICENSE-MODEL](LICENSE-MODEL). 학습 · 연구 등 비상업 목적으로 자유롭게 쓸 수 있고, 상업적 이용은 핑크랩의 사전 허락이 필요합니다.
