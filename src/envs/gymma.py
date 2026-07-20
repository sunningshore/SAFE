from collections.abc import Iterable
import warnings

import gymnasium as gym
import matplotlib.pyplot as plt
from gymnasium.spaces import flatdim
from gymnasium.wrappers import TimeLimit
import numpy as np

from .multiagentenv import MultiAgentEnv
from .wrappers import FlattenObservation
import envs.pretrained as pretrained  # noqa

import highway_env
from gymnasium.wrappers import RecordVideo
highway_env._register_highway_envs()

try:
    from .pz_wrapper import PettingZooWrapper  # noqa
except ImportError:
    warnings.warn(
        "PettingZoo is not installed, so these environments will not be available! To install, run `pip install pettingzoo`"
    )

try:
    from .vmas_wrapper import VMASWrapper  # noqa
except ImportError:
    warnings.warn(
        "VMAS is not installed, so these environments will not be available! To install, run `pip install 'vmas[gymnasium]'`"
    )


class GymmaWrapper(MultiAgentEnv):
    def __init__(
        self,
        key,
        time_limit,
        pretrained_wrapper,
        seed,
        common_reward,
        reward_scalarisation,
        **kwargs,
    ):
        # print('key: ', key)
        # print('kwargs: ', kwargs['continuous_actions'])
        # key = "highway_env.envs:highway-v0"
        # kwargs = {"render_mode": "rgb_array"}

        self._env = gym.make(
            "highway-v0",
            render_mode="rgb_array",
            config={
                "controlled_vehicles": kwargs['controlled_vehicles'],  # Two controlled vehicles
                "vehicles_count": kwargs['vehicles_count'],  # A single other vehicle, for the sake of visualisation
                "lanes_count": kwargs['controlled_vehicles'] * 2,
            }
        )

        # self._env = RecordVideo(self._env, video_folder="run",
        #                   episode_trigger=lambda e: True)  # record all episodes
        # self._env.unwrapped.set_record_video_wrapper(self._env)

        try:
            self.discrete_action = self._env.unwrapped.discrete
        except:
            self.discrete_action = not kwargs['continuous_actions']

        if not self.discrete_action:
            self._env.unwrapped.config.update({
                "observation": {
                    "type": "MultiAgentObservation",
                    "observation_config": {
                        "type": "Kinematics",
                    }
                },
                "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "ContinuousAction",
                        "longitudinal": False
                    }
                }
            })
        else:
            self._env.unwrapped.config.update({
                "observation": {
                    "type": "MultiAgentObservation",
                    "observation_config": {
                        "type": "Kinematics",
                    }
                },
                "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        # "type": "DiscreteAction",
                        "type": "DiscreteMetaAction",
                        "longitudinal": False
                    }
                }
            })

        self._seed = seed
        try:
            self._env.unwrapped.seed(self._seed)
        except:
            self._env.reset(seed=self._seed)

        # print('----------------------------------------------------------')
        # print('controlled_vehicles: ', self._env.unwrapped.controlled_vehicles)
        # print('observation_space: ', self._env.observation_space)
        # print('----------------------------------------------------------')
        # self._env = gym.make(f"{key}", **kwargs)
        self._env = TimeLimit(self._env, max_episode_steps=time_limit)
        self._env = FlattenObservation(self._env)

        # print('----------------------------------------------------------')
        # print('observation_space: ', self._env.observation_space)
        # print('----------------------------------------------------------')

        if pretrained_wrapper:
            self._env = getattr(pretrained, pretrained_wrapper)(self._env)

        self.n_agents = self._env.unwrapped.n_agents
        self.n_obstacles = kwargs['vehicles_count']
        self.n_lanes = self.n_agents * 2

        self.episode_limit = time_limit
        self._obs = None
        self._info = None

        # self.longest_action_space = max(self._env.action_space, key=lambda x: x.shape[0])
        # self.longest_observation_space = max(
        #     self._env.observation_space, key=lambda x: x.shape
        # )
        self.longest_action_space = self._env.action_space[0]
        self.longest_observation_space = self._env.observation_space[0]
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

        # try:
        #     self.discrete_action = self._env.unwrapped.discrete
        # except:
        #     self.discrete_action = not kwargs['continuous_actions']
        #
        # self._seed = seed
        # try:
        #     self._env.unwrapped.seed(self._seed)
        # except:
        #     self._env.reset(seed=self._seed)

        # print('----------------------------------------------------------')
        # print('observation_space: ', self._env.observation_space)
        # print('----------------------------------------------------------')

        self.common_reward = common_reward
        if self.common_reward:
            if reward_scalarisation == "sum":
                self.reward_agg_fn = lambda rewards: sum(rewards)
            elif reward_scalarisation == "mean":
                self.reward_agg_fn = lambda rewards: sum(rewards) / len(rewards)
            else:
                raise ValueError(
                    f"Invalid reward_scalarisation: {reward_scalarisation} (only support 'sum' or 'mean')"
                )

    def _pad_observation(self, obs):
        return [
            np.pad(
                o,
                (0, self.longest_observation_space.shape[0] - len(o)),
                "constant",
                constant_values=0,
            )
            for o in obs
        ]

    def step(self, actions):
        """Returns obss, reward, terminated, truncated, info"""
        # print('actions: ', actions)
        # actions = [a for a in actions]
        # Highway_env only
        try:
            actions = [a.cpu().numpy() for a in actions]
            actions = tuple(actions)
        except:
            actions = [a for a in actions]
            actions = tuple(actions)

        # print('----------------------------------------------------------')
        # print('actions: ', actions)
        # print('----------------------------------------------------------')

        obs, reward, done, truncated, self._info = self._env.step(actions)
        # self._obs = self._pad_observation(obs)
        self._obs = obs

        # plt.pause(1)
        # print('Reward: ', reward)
        # if done:
        #     print('Collide!')
        # print('----------------------------------------------------------')
        # print('self._info : ', self._info)
        # print('----------------------------------------------------------')

        if self.common_reward and isinstance(reward, Iterable):
            reward = float(self.reward_agg_fn(reward))
        elif not self.common_reward and not isinstance(reward, Iterable):
            warnings.warn(
                "common_reward is False but received scalar reward from the environment, returning reward as is"
            )

        if isinstance(done, Iterable):
            done = all(done)
        return self._obs, reward, done, truncated, self._info

    def get_obs(self):
        """Returns all agent observations in a list"""
        return self._obs

    def get_obs_agent(self, agent_id):
        """Returns observation for agent_id"""
        raise self._obs[agent_id]

    def get_obs_size(self):
        """Returns the shape of the observation"""
        return flatdim(self.longest_observation_space)

    def get_state(self):
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self):
        """Returns the shape of the state"""
        if hasattr(self._env.unwrapped, "state_size"):
            return self._env.unwrapped.state_size
        return self.n_agents * flatdim(self.longest_observation_space)

    def get_avail_actions(self):
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)
        return avail_actions

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        valid = flatdim(self._env.action_space[agent_id]) * [1]
        if self.discrete_action:
            invalid = [0] * (self.longest_action_space.n - len(valid))
        else:
            invalid = []
        return valid + invalid

    def get_total_actions(self):
        """Returns the total number of actions an agent could ever take"""
        # TODO: This is only suitable for a discrete 1 dimensional action space for each agent
        return flatdim(self.longest_action_space)

    def reset(self, seed=None, options=None):
        """Returns initial observations and info"""
        obs, info = self._env.reset(seed=seed, options=options)
        # self._obs = self._pad_observation(obs)

        vehicle_start_ind = (self.n_lanes // 2) - (self.n_agents // 2)
        # UAVs
        for idx, vehicle in enumerate(self._env.unwrapped.controlled_vehicles):
            # vehicle.position = np.array([180.0 - idx * 3.0 * np.random.rand() * 3, 0.0 + (idx + vehicle_start_ind) * 4.0])
            vehicle.position = np.array([180.0 - 20.0 * np.random.rand(), 0.0 + (idx + vehicle_start_ind) * 4.0])
        # Obstacles
        obstacle_start_ind = (self.n_lanes // 2) - (self.n_obstacles // 2)
        idx = 1
        for vehicle in self._env.unwrapped.road.vehicles:
            vehicle_type = str(vehicle)[0:3]
            if vehicle_type == 'Veh':
                pass
            elif vehicle_type == 'IDM':
                # vehicle.position = np.array([230.0 - idx * 3.0 * np.random.rand() * 3, 0.0 + (idx + obstacle_start_ind) * 4.0])
                vehicle.position = np.array([230.0 - 20.0 * np.random.rand(), 0.0 + (idx + obstacle_start_ind) * 4.0])
                idx += 1
            else:
                pass
        if not self.discrete_action:
            action_swarm = tuple(np.zeros([self.n_agents, 1], float))
        else:
            action_swarm = tuple(tuple([0]) * self.n_agents)

        # print('action_swarm', action_swarm)
        obs, _, _, _, _ = self._env.step(action_swarm)

        self._obs = obs
        return self._obs, info

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()

    def seed(self, seed=None):
        return self._env.unwrapped.seed(seed)

    def save_replay(self):
        pass

    def get_stats(self):
        return {}
