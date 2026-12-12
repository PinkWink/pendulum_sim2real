# 5편 — 센서와 Domain Randomization · 파일 하나로 내보내기

[← 목록](../../README.md#편별-따라-하기)

모든 명령은 `~/PinkLAB/IsaacLab` 에서 실행합니다. 설치는 [README](../../README.md#설치) 를 보세요.

```bash
cd ~/PinkLAB/IsaacLab
```

> 숫자는 강좌를 만든 PC(RTX 5060 Ti 16GB, seed 1)의 결과입니다. 다른 PC 에서는 조금 다를 수 있습니다.
> `--checkpoint` 를 주지 않으면 가장 최근 학습의 마지막 정책을 씁니다. `<결과 폴더>` 는 학습할 때마다 `logs/` 아래에 생기는 날짜 · 시각 이름의 폴더입니다.

## 1. 센서와 값의 범위를 넣고 학습

`my_gap.py` 에서 값을 범위로 바꾸고, 센서를 켜고, `encoder()` 의 `return` 줄을 고칩니다. (채운 모습: `answer/my_gap_final.py`)

```python
DELAY_MS = (30.0, 50.0)
ACCEL_GAIN = (0.7, 0.9)
VISCOUS = (1.5, 2.5)
COULOMB = (1.5, 2.5)
SENSOR_MODEL = True
    return torch.round(theta / step) * step + noise * torch.randn_like(theta)
```

```bash
grep -n -E '^(DELAY_MS|ACCEL_GAIN|VISCOUS|COULOMB|SENSOR_MODEL)|^    return ' ~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 2000 --name final
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/play.py --headless --num_envs 256 --seconds 8     # 내 시뮬레이션에서도 평가
```

결과: 빨간 진자에서 20번 가운데 **20번** 섭니다(평균 1.73초). (학습을 건너뛰려면 `--checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/final.pt`)

## 2. ONNX 파일 하나로 내보내기

```bash
./isaaclab.sh -p -m pip install onnxruntime        # 처음 한 번
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/export_onnx.py        # 가장 최근 학습의 마지막 정책 → 그 결과 폴더의 policy.onnx
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --onnx ~/PinkLAB/pendulum_sim2real/pendulum/logs/<결과 폴더>/policy.onnx
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8 --onnx ~/PinkLAB/pendulum_sim2real/pendulum/logs/<결과 폴더>/policy.onnx
```

결과: ONNX 로 내보낸 정책도 20번 가운데 **20번** 섭니다(평균 1.73초).
