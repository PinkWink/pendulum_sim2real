# 3편 — 시뮬레이션에서는 섰는데 (Reality Gap) · 무엇이 다른가

[← 목록](../../README.md#편별-따라-하기)

모든 명령은 `~/PinkLAB/IsaacLab` 에서 실행합니다. 설치는 [README](../../README.md#설치) 를 보세요.

```bash
cd ~/PinkLAB/IsaacLab
```

> 숫자는 강좌를 만든 PC(RTX 5060 Ti 16GB, seed 1)의 결과입니다. 다른 PC 에서는 조금 다를 수 있습니다.
> `--checkpoint` 를 주지 않으면 가장 최근 학습의 마지막 정책을 씁니다. `<결과 폴더>` 는 학습할 때마다 `logs/` 아래에 생기는 날짜 · 시각 이름의 폴더입니다.

이 편부터 `pendulum_sim2real` 폴더를 씁니다. `pretrained/ideal.pt` 는 2편과 같은 방법으로 미리 학습해 둔 정책입니다.

## 1. 내 시뮬레이션에서는 서고, 빨간 진자에서는 서지 못함

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/play.py --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt          # 내 시뮬레이션 16대
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt       # 빨간 진자(창)
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8 --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt
```

결과: 빨간 진자에서 20번 가운데 **0번** 섭니다.

## 2. 내 시뮬레이션이 가정하고 있는 값

```bash
grep -n -E '^(DELAY_MS|ACCEL_GAIN|VISCOUS|COULOMB|SENSOR_MODEL)' ~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py
```

## 3. 기록을 겹쳐 보기

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/play.py --headless --num_envs 256 --seconds 8 --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt --trace ~/PinkLAB/pendulum_sim2real/trace_sim.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8 --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt --trace ~/PinkLAB/pendulum_sim2real/trace_real.csv
head -5 ~/PinkLAB/pendulum_sim2real/trace_real.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/plot_trace.py ~/PinkLAB/pendulum_sim2real/trace_sim.csv ~/PinkLAB/pendulum_sim2real/trace_real.csv --zoom 0.4 --out ~/PinkLAB/pendulum_sim2real/trace_zoom.png
```

`trace_zoom.png` 를 열면 처음 0.4초 동안 두 기록이 어긋나는 것이 보입니다(빨간 진자가 약 40 ms 늦게 움직임).

## 4. 지연만 넣고 다시 학습

`~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py` 에서 두 줄을 고칩니다. (채운 모습: `answer/my_gap_delay.py`)

```python
DELAY_MS = (40.0, 40.0)
    return history[rows, delay_steps]
```

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 1000 --name delay
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py                                   # 방금 학습한 정책을 빨간 진자에(창)
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8
```

결과: 여전히 20번 가운데 **0번**. 지연만으로는 모자랍니다. (학습을 건너뛰려면 `--checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/delay.pt`)
