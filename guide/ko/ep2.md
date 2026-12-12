# 2편 — 보상 식 하나가 가른 것 · 어느 정책을 쓸 것인가

[← 목록](../../README.md#편별-따라-하기)

모든 명령은 `~/PinkLAB/IsaacLab` 에서 실행합니다. 설치는 [README](../../README.md#설치) 를 보세요.

```bash
cd ~/PinkLAB/IsaacLab
```

> 숫자는 강좌를 만든 PC(RTX 5060 Ti 16GB, seed 1)의 결과입니다. 다른 PC 에서는 조금 다를 수 있습니다.
> `--checkpoint` 를 주지 않으면 가장 최근 학습의 마지막 정책을 씁니다. `<결과 폴더>` 는 학습할 때마다 `logs/` 아래에 생기는 날짜 · 시각 이름의 폴더입니다.

## 1. upright 항만 채우고 학습

`~/PinkLAB/pendulum_rl/pendulum/my_reward.py` 의 `upright_score` 에서 `raise …` 줄을 지우고 아래 한 줄을 적습니다. (채운 모습: `answer/my_reward_upright.py`)

```python
    return (1.0 + torch.cos(theta)) / 2.0
```

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py                                # upright_score 세 줄이 '맞음'
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py --headless --max_iterations 300     # 300번 학습
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8     # 256대로 평가
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py                                        # 창으로 보기
```

결과: 256대 가운데 **0대**가 섭니다. upright 의 평균은 0.5 근처에 머뭅니다.

## 2. energy 항을 더하고 다시 학습

`my_reward.py` 의 `energy` 를 채웁니다. 채운 모습은 `answer/my_reward_energy.py` 에 있습니다.

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py                                # 모두 맞음
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py --headless                             # 600번 학습(기본값)
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py
```

결과: 256대 가운데 **256대**가 섭니다(서기까지 평균 1.22초).

## 3. 어느 정책을 쓸 것인가

학습 도중에 저장된 정책을 하나씩 평가합니다. 숫자만 바꿔 가며 실행합니다(100 · 200 · 300 · 400 · 500 · 599).

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8 --checkpoint ~/PinkLAB/pendulum_rl/pendulum/logs/<결과 폴더>/model_100.pt
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8 --checkpoint ~/PinkLAB/pendulum_rl/pendulum/logs/<결과 폴더>/model_599.pt
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8     # 같은 평가를 두 번: 같은 결과
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py
```

## 4. 빨간 진자 처음 보기

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/real/run_on_real.py --checkpoint ~/PinkLAB/pendulum_rl/pendulum/logs/<결과 폴더>/model_0.pt     # 학습하기 전의 정책: 매달려 있음
```
