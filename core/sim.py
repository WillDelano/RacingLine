import gymnasium
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO

class MyEnv(gymnasium.Env):
    def __init__(self, track, max_speed, width):
        super().__init__()
            
        self.action_space = spaces.Box(
            low = -width/2,
            high= width/2,
            shape=(1,),
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(4,),
            dtype=np.float32
        )
        self.state_size
        self.racing_line = track.copy()

    def reset(self):
        self.step_count = 0

        observation = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return observation

    def step(self, action):
        self.step_count += 1

        # Arbitrary physics
        reward = -abs(action[0])

        observation = np.array([
            action[0],
            self.step_count,
            0.0
        ], dtype=np.float32)

        done = self.step_count >= 100

        info = {}

        return observation, reward, done, info

env = MyEnv()

model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1
)

model.learn(total_timesteps=100_000)

obs = env.reset()

done = False
while not done:
    action, _ = model.predict(obs)
    obs, reward, done, info = env.step(action)