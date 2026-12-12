# 1편 — 강화학습은 무엇을 배우나

[← 목록](../../README.md#편별-따라-하기)

모든 명령은 `~/PinkLAB/IsaacLab` 에서 실행합니다. 설치는 [README](../../README.md#설치) 를 보세요.

```bash
cd ~/PinkLAB/IsaacLab
```

## 1. 설치

1편에서 설명하는 네 단계(Isaac Sim → Isaac Lab → 실습 파일 → 확인)의 명령은 [README 의 설치 절](../../README.md#설치)에 있습니다.

## 2. 확인

```bash
cd ~/PinkLAB/IsaacLab
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
```

`아직 채우지 않음` 이라는 줄이 나오면 준비가 끝난 것입니다. 빈칸은 2편에서 채웁니다.

## 3. 1편에 나오는 화면

1편에 나오는 진자 화면(한 대가 서는 모습, 4096대가 함께 학습하는 모습, 빨간 진자)은 2편 이후에 직접 만들게 되는 결과입니다. 2편에서 보상을 채우고 학습을 마친 뒤에 아래 명령으로 같은 화면을 볼 수 있습니다.

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --num_envs 1 --eye 0.55 0.55 0.36    # 내 시뮬레이션의 진자 한 대
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/real/run_on_real.py                                     # 같은 정책을 빨간 진자에
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py                                       # 창을 띄우고 4096대로 학습
```
