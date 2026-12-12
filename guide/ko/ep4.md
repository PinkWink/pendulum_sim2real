# 4편 — 실물을 재다: 놓아 보기 · 밀어 보기

[← 목록](../../README.md#편별-따라-하기)

모든 명령은 `~/PinkLAB/IsaacLab` 에서 실행합니다. 설치는 [README](../../README.md#설치) 를 보세요.

```bash
cd ~/PinkLAB/IsaacLab
```

> 숫자는 강좌를 만든 PC(RTX 5060 Ti 16GB, seed 1)의 결과입니다. 다른 PC 에서는 조금 다를 수 있습니다.
> `--checkpoint` 를 주지 않으면 가장 최근 학습의 마지막 정책을 씁니다. `<결과 폴더>` 는 학습할 때마다 `logs/` 아래에 생기는 날짜 · 시각 이름의 폴더입니다.

## 1. 놓아 보기 (자유진동 → 마찰)

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_swing.py                 # 창으로 보기: 진자를 들었다 놓음
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_swing.py --headless      # 기록만: real/swing_real.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_swing.py             # 창으로 보기
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_swing.py --headless
```

결과: 점성 마찰 **2.00배**, 쿨롱 마찰 **2.00배**.

## 2. 밀어 보기 (step response → 지연 · 가속)

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_step.py                  # 창으로 보기: 팔을 짧게 밂
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_step.py --headless       # 기록만: real/step_real.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_step.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_step.py --headless
```

결과: 지연 **40 ms**, 가속 **0.80배**.

## 3. 잰 값을 넣고 학습

`my_gap.py` 의 세 줄을 잰 값으로 고칩니다. (채운 모습: `answer/my_gap_measured.py`)

```python
ACCEL_GAIN = (0.8, 0.8)
VISCOUS = (2.0, 2.0)
COULOMB = (2.0, 2.0)
```

```bash
grep -n -E '^(ACCEL_GAIN|VISCOUS|COULOMB)' ~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 1000 --name measured
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8
```

결과: 20번 가운데 **18번** 섭니다. (학습을 건너뛰려면 `--checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/measured.pt`)
