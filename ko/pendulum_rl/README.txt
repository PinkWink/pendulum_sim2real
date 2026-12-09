핑크랩 펜듈럼으로 배우는 강화학습 - pendulum_rl (진자로 첫 학습)

이 폴더를 둘 곳:  ~/PinkLAB/pendulum_rl      (Isaac Lab 은 ~/PinkLAB/IsaacLab)

pendulum/my_reward.py      내가 채우는 보상 (upright_score · energy)  <- 고치는 파일은 이것 하나
pendulum/check_reward.py   맞게 채웠는지 확인
pendulum/pendulum_env.py   진자 과제 (관측 · 행동 · 보상 · 리셋)
pendulum/ppo_cfg.py        PPO 설정
pendulum/train.py          학습
pendulum/play.py           학습한 정책을 내 시뮬레이션에서 재생 · 평가
pendulum/answer/           채운 모습 (my_reward_upright.py · my_reward_energy.py)
real/run_on_real.py        같은 정책을 빨간 진자에 올려 봄 (빨간 진자 = 값을 숨겨 둔, 실물 역할의 진자. 안은 볼 수 없음)

시작:
  cd ~/PinkLAB/IsaacLab
  ./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
