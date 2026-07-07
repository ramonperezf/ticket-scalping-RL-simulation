"""
Wraps Stable-Baselines3's PPO to train a scalper agent against a
given OnSaleEnv. Supports repeated retraining across rounds of the
co-evolutionary loop, and saving/loading a trained policy to disk.
"""

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


class ScalperAgent:

    def __init__(self, env_factory, seed=None, n_envs=1):
        self.env_factory = env_factory
        self.seed = seed
        self.n_envs = n_envs
        self.model = None

    def train(self, total_timesteps, verbose=0):
        vec_env = make_vec_env(self.env_factory, n_envs=self.n_envs, seed=self.seed)

        if self.model is None:
            self.model = PPO("MlpPolicy", vec_env, seed=self.seed, verbose=verbose)
        else:
            self.model.set_env(vec_env)

        self.model.learn(total_timesteps=total_timesteps, reset_num_timesteps=False)

    def act(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return action

    def save(self, path):
        self.model.save(path)

    def load(self, path, env_factory):
        self.env_factory = env_factory
        self.model = PPO.load(path)