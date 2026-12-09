핑크랩 펜듈럼으로 배우는 강화학습 - pendulum_sim2real (진자 Sim-to-Real)

이 폴더를 둘 곳:  ~/PinkLAB/pendulum_sim2real      (Isaac Lab 은 ~/PinkLAB/IsaacLab)

pendulum/my_gap.py         내 시뮬레이션과 빨간 진자의 차이 (지연 · 측정한 값 · 센서와 범위)  <- 고치는 파일은 이것 하나
pendulum/check_gap.py      맞게 채웠는지 확인
pendulum/pendulum_env.py   진자 과제 (pendulum_rl 의 것 + "# sim2real" 표시가 붙은 줄)
pendulum/my_reward.py      pendulum_rl 에서 채운 보상 (그대로 씀)
pendulum/train.py · play.py · ppo_cfg.py     학습 · 재생 · PPO 설정
pendulum/plot_trace.py     기록(CSV) 두 개를 겹쳐 그림
pendulum/fit_swing.py      자유진동 기록에 맞는 마찰 찾기
pendulum/fit_step.py       스텝 응답 기록에 맞는 지연 · 가속 배율 찾기
pendulum/export_onnx.py    정책을 ONNX 파일로 내보냄
pendulum/answer/           채운 모습 (my_gap_delay.py · my_gap_measured.py · my_gap_final.py)
real/run_on_real.py        정책을 빨간 진자에 올려 봄 (빨간 진자 = 값을 숨겨 둔, 실물 역할의 진자. 안은 볼 수 없음)
real/measure_swing.py      빨간 진자의 자유진동을 기록
real/measure_step.py       빨간 진자의 스텝 응답을 기록
pretrained/                미리 학습해 둔 정책
    ideal.pt      차이를 넣지 않고 학습        delay.pt     지연만 넣고 학습
    measured.pt   측정한 값을 넣고 학습        final.pt     범위 + 센서를 넣고 학습

시작:
  cd ~/PinkLAB/IsaacLab
  ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
