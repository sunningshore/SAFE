from functools import partial

import numpy as np

from components.episode_buffer import EpisodeBatch
from envs import REGISTRY as env_REGISTRY
from envs import register_smac, register_smacv2
from setuptools.sandbox import save_path
import os


class EpisodeRunnerCODE:
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.batch_size = self.args.batch_size_run
        assert self.batch_size == 1

        # registering both smac and smacv2 causes a pysc2 error
        # --> dynamically register the needed env
        if self.args.env == "sc2":
            register_smac()
        elif self.args.env == "sc2v2":
            register_smacv2()

        self.env = env_REGISTRY[self.args.env](
            **self.args.env_args,
            common_reward=self.args.common_reward,
            reward_scalarisation=self.args.reward_scalarisation,
        )
        self.episode_limit = self.env.episode_limit
        self.t = 0

        self.t_env = 0

        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}

        # Log the first run
        self.log_train_stats_t = -1000000

    def setup(self, scheme, groups, preprocess, mac):
        self.new_batch = partial(
            EpisodeBatch,
            scheme,
            groups,
            self.batch_size,
            self.episode_limit + 1,
            preprocess=preprocess,
            device=self.args.device,
        )
        self.mac = mac

    def get_env_info(self):
        return self.env.get_env_info()

    def save_replay(self):
        self.env.save_replay()

    def close_env(self):
        self.env.close()

    def reset(self):
        self.batch = self.new_batch()
        self.env.reset()
        self.t = 0

    def run(self, test_mode=False):
        self.reset()

        # print(self.env.action_space, self.env.observation_space)

        # print('self.args: ', self.args)
        # print('self.args.env_args: ', self.args.env_args)
        save_path = '/home/' + os.environ['USERNAME'] + '/Documents/Scripts/epymarl-main/results/'
        try:
            algo_name = self.args.name + '_' + 'Sigma' + self.args.decSigma + 'Factor' + self.args.decFactor + '_' + str(self.args.env_args['agent_num']) + 'u' + str(self.args.env_args['obs_num']) + 'o'
        except:
            algo_name = self.args.name + '_' + 'Sigma' + self.args.decSigma + 'Factor' + self.args.decFactor + '_' + str(self.args.env_args['controlled_vehicles']) + 'v' + str(self.args.env_args['vehicles_count']) + 'o'

        algo_name = 'baseline_most_frequent_' + 'Sigma' + self.args.decSigma + 'Factor' + self.args.decFactor + '_' + str(self.args.env_args['controlled_vehicles']) + 'v' + str(self.args.env_args['vehicles_count']) + 'o'

        id__ = self.args.id

        terminated = False
        if self.args.common_reward:
            episode_return = 0
        else:
            episode_return = np.zeros(self.args.n_agents)
        self.mac.init_hidden(batch_size=self.batch_size)

        t = 0
        while not terminated:
            # print('----------------------------------------------------------')
            # print('env.available_actions: ', self.env.get_avail_actions())
            # print('----------------------------------------------------------')
            pre_transition_data = {
                "state": [self.env.get_state()],
                "avail_actions": [self.env.get_avail_actions()],
                "obs": [self.env.get_obs()],
            }

            # print(t, self.env.get_obs())

            self.batch.update(pre_transition_data, ts=self.t)

            # Pass the entire batch of experiences up till now to the agents
            # Receive the actions for each agent at this timestep in a batch of size 1
            actions = self.mac.select_actions(
                self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
            )

            # It means that either the observations or actions, or both are wrong. The environment terminates quite early.
            # print('----------------------------------------------------------')
            # print('actions: ', actions)
            # print('actions detach: ', actions.detach())
            # print('actions numpy: ', tuple(actions[0].cpu().numpy()))
            # print('----------------------------------------------------------')

            # print('actions: ', actions)
            # print(actions.shape)

            _, reward, terminated, truncated, env_info = self.env.step(actions[0])
            terminated = terminated or truncated
            if test_mode and self.args.render:
                self.env.render()
            # self.env.render()
            episode_return += reward

            # print(actions)
            # t += 1
            # print(self.t, t, terminated)

            post_transition_data = {
                "actions": actions,
                "terminated": [(terminated != env_info.get("episode_limit", False),)],
            }
            if self.args.common_reward:
                post_transition_data["reward"] = [(reward,)]
            else:
                post_transition_data["reward"] = [tuple(reward)]

            # print('post_transition_data: ', post_transition_data)
            self.batch.update(post_transition_data, ts=self.t)
            self.t += 1

        last_data = {
            "state": [self.env.get_state()],
            "avail_actions": [self.env.get_avail_actions()],
            "obs": [self.env.get_obs()],
        }
        if test_mode and self.args.render:
            print(f"Episode return: {episode_return}")
        self.batch.update(last_data, ts=self.t)

        # Select actions in the last stored state
        actions = self.mac.select_actions(
            self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
        )
        # print('----------------------------------------------------------')
        # print('actions: ', actions)
        # print('----------------------------------------------------------')
        self.batch.update({"actions": actions}, ts=self.t)

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""

        # print('----------------------------------------------------------')
        # print(cur_stats)
        # print(env_info)
        # print('----------------------------------------------------------')

        # Comment out for Highway_env only
        # cur_stats.update(
        #     {
        #         k: cur_stats.get(k, 0) + env_info.get(k, 0)
        #         for k in set(cur_stats) | set(env_info)
        #     }
        # )
        cur_stats["n_episodes"] = 1 + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = self.t + cur_stats.get("ep_length", 0)

        if not test_mode:
            self.t_env += self.t

        cur_returns.append(episode_return)
        # print('episode return: {}'.format(episode_return))
        filename = save_path + algo_name + "_ep_reward_" + str(id__) + ".csv"
        if not test_mode:
            f = open(filename, 'a')
            # try:
            #     f = open(filename, 'a')
            # except FileNotFoundError:
            #     f = open(filename, "x")
            np.savetxt(f, [episode_return], delimiter=", ", fmt='%f')
            # f.write("\n")
            f.close()
            # np.savetxt(algo_name + "_ep_reward_" + str(id__) + ".csv", episode_return, delimiter=", ", fmt='%f')

        if test_mode and (len(self.test_returns) == self.args.test_nepisode):
            self._log(cur_returns, cur_stats, log_prefix)
        elif self.t_env - self.log_train_stats_t >= self.args.runner_log_interval:
            self._log(cur_returns, cur_stats, log_prefix)
            if hasattr(self.mac.action_selector, "epsilon"):
                self.logger.log_stat(
                    "epsilon", self.mac.action_selector.epsilon, self.t_env
                )
            self.log_train_stats_t = self.t_env

        return self.batch

    def _log(self, returns, stats, prefix):
        if self.args.common_reward:
            self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
            self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        else:
            for i in range(self.args.n_agents):
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_mean",
                    np.array(returns)[:, i].mean(),
                    self.t_env,
                )
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_std",
                    np.array(returns)[:, i].std(),
                    self.t_env,
                )
            total_returns = np.array(returns).sum(axis=-1)
            self.logger.log_stat(
                prefix + "total_return_mean", total_returns.mean(), self.t_env
            )
            self.logger.log_stat(
                prefix + "total_return_std", total_returns.std(), self.t_env
            )
        returns.clear()

        for k, v in stats.items():
            if k != "n_episodes":
                self.logger.log_stat(
                    prefix + k + "_mean", v / stats["n_episodes"], self.t_env
                )
        stats.clear()
