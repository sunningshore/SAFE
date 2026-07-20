import copy

import torch as th
from torch.optim import Adam

from components.episode_buffer import EpisodeBatch
from components.standarize_stream import RunningMeanStd
from modules.critics import REGISTRY as critic_registry

import os
import numpy as np


class CODELearner:
    def __init__(self, mac, scheme, logger, args):
        assert args.common_reward, "CODE only supports common reward setting"
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.mac = mac
        self.logger = logger

        self.last_target_update_step = 0
        self.critic_training_steps = 0

        self.log_stats_t = -self.args.learner_log_interval - 1

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.target_critic = copy.deepcopy(self.critic)

        self.agent_params = list(mac.parameters())
        self.critic_params = list(self.critic.parameters())

        self.agent_optimiser = Adam(params=self.agent_params, lr=args.lr)
        self.critic_optimiser = Adam(params=self.critic_params, lr=args.lr)

        device = "cuda" if args.use_cuda else "cpu"
        if self.args.standardise_returns:
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        if self.args.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):

        save_path = '/home/' + os.environ['USERNAME'] + '/Documents/Scripts/epymarl-main/results/'
        # try:
        #     algo_name = self.args.name + '_' + 'Sigma' + self.args.decSigma + 'Factor' + self.args.decFactor + '_' + str(self.args.env_args['agent_num']) + 'u' + str(self.args.env_args['obs_num']) + 'o'
        # except:
        #     algo_name = self.args.name + '_' + 'Sigma' + self.args.decSigma + 'Factor' + self.args.decFactor + '_' + str(self.args.env_args['controlled_vehicles']) + 'v' + str(self.args.env_args['vehicles_count']) + 'o'
        #
        # algo_name = 'baseline_most_frequent_' + 'Sigma' + self.args.decSigma + 'Factor' + self.args.decFactor + '_' + str(self.args.env_args['controlled_vehicles']) + 'v' + str(self.args.env_args['vehicles_count']) + 'o'
        #
        # id__ = self.args.id

        # Get the relevant quantities
        bs = batch.batch_size
        max_t = batch.max_seq_length
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"][:, :-1]

        if self.args.standardise_rewards:
            self.rew_ms.update(rewards)
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        critic_mask = mask.clone()

        # mask = mask.repeat(1, 1, self.n_agents).view(-1)
        q_vals, critic_train_stats = self._train_critic(
            batch, rewards, terminated, actions, avail_actions, critic_mask, bs, max_t
        )
        # print('----------------------------------------------------------')
        # print('actions shape: ', actions.shape)
        # print('batch shape: ', batch.shape)
        # print('----------------------------------------------------------')
        # q_vals, q_vals_op, q_vals_op_dec, critic_train_stats = self._train_critic(
        #     batch, rewards, terminated, actions, avail_actions, critic_mask, bs, max_t
        # )
        # print('----------------------------------------------------------')
        # print('q_vals shape: ', q_vals.shape)
        # print('critic_train_stats: ', critic_train_stats)
        # print('----------------------------------------------------------')

        actions = actions[:, :-1]

        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time
        # print('----------------------------------------------------------')
        # print('agent_outs shape: ', agent_outs.shape)
        # print('mac_out: ', mac_out.shape)
        # print('batch action shape: ', batch['actions'].shape)
        # print('----------------------------------------------------------')
        # batch['actions'] = mac_out

        _, q_vals_op, q_vals_op_dec = self.critic(batch, mac_out)
        # print('----------------------------------------------------------')
        # print('q_vals_op: ', q_vals_op.shape)
        # print('----------------------------------------------------------')
        q_vals_op, q_vals_op_dec = q_vals_op[:, :-1], q_vals_op_dec[:, :-1]
        # print('----------------------------------------------------------')
        # print('q_vals: ', q_vals.shape)
        # print('q_tot: ', q_vals_op.shape)
        # print('baseline: ', q_vals_op_dec.shape)
        # print('advantage: ', (q_vals_op-q_vals_op_dec).shape)
        # print('----------------------------------------------------------')

        # for agent_id in range(self.args.env_args['controlled_vehicles']):
        #     filename = save_path + "counterfactual_baseline_agent_" + str(agent_id) + ".csv"
        #     f = open(filename, 'a')
        #     # try:
        #     #     f = open(filename, 'a')
        #     # except FileNotFoundError:
        #     #     f = open(filename, "x")
        #     np.savetxt(f, np.array([th.squeeze(q_vals[0, :, agent_id, 0]).cpu().detach().numpy(), th.squeeze(q_vals_op[0, :, agent_id, 0]).cpu().detach().numpy(), th.squeeze(q_vals_op_dec[0, :, agent_id, 0]).cpu().detach().numpy(), th.squeeze(q_vals_op[0, :, agent_id, 0]).cpu().detach().numpy() - th.squeeze(q_vals_op_dec[0, :, agent_id, 0]).cpu().detach().numpy()]), delimiter=' ', fmt='%10.8f')
        #     # f.write("\n")
        #     f.close()
        #     # np.savetxt(algo_name + "_ep_reward_" + str(id__) + ".csv", episode_return, delimiter=", ", fmt='%f')

        # Calculated baseline
        q_vals_op = q_vals_op.reshape(-1, 1)
        q_vals_op_dec = q_vals_op_dec.reshape(-1, bs, max_t-1, self.n_agents, 1)
        q_vals_op_dec = q_vals_op_dec.mean(dim=0)
        q_vals_op_dec = q_vals_op_dec.reshape(-1, 1)
        # print('----------------------------------------------------------')
        # print('q_vals_op: ', q_vals_op.shape)
        # print('q_vals_op_dec: ', q_vals_op_dec.shape)
        # print('----------------------------------------------------------')
        # pi = mac_out.view(-1, 1)
        baseline = q_vals_op_dec.detach()

        # Calculate policy grad with mask
        # q_taken = th.gather(q_vals, dim=1, index=actions.reshape(-1, 1)).squeeze(1)
        # pi_taken = th.gather(pi, dim=1, index=actions.reshape(-1, 1)).squeeze(1)
        # pi_taken[mask == 0] = 1.0
        # log_pi_taken = th.log(pi_taken)

        advantages = (q_vals_op - baseline).mean()
        # advantages = q_vals_op.mean()
        code_loss = - advantages

        # print('----------------------------------------------------------')
        # print('q_vals: ', q_vals.shape)
        # print('q_vals_op: ', q_vals_op.shape)
        # print('baseline: ', baseline.shape)
        # print('advantages: ', advantages.shape)
        # print('----------------------------------------------------------')

        # print('----------------------------------------------------------')
        # print('q_vals_op: ', th.mean(q_vals_op))
        # print('baseline: ', th.mean(baseline))
        # print('advantages: ', advantages)
        # print('----------------------------------------------------------')
        # entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)
        # code_loss = (
        #     -(
        #         (advantages * log_pi_taken + self.args.entropy_coef * entropy) * mask
        #     ).sum()
        #     / mask.sum()
        # )

        # Optimise agents
        self.agent_optimiser.zero_grad()
        code_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(
            self.agent_params, self.args.grad_norm_clip
        )
        self.agent_optimiser.step()

        self.critic_training_steps += 1

        if (
            self.args.target_update_interval_or_tau > 1
            and (self.critic_training_steps - self.last_target_update_step)
            / self.args.target_update_interval_or_tau
            >= 1.0
        ):
            self._update_targets_hard()
            self.last_target_update_step = self.critic_training_steps
        elif self.args.target_update_interval_or_tau <= 1.0:
            self._update_targets_soft(self.args.target_update_interval_or_tau)

        # if t_env - self.log_stats_t >= self.args.learner_log_interval:
            # ts_logged = len(critic_train_stats["critic_loss"])
            # for key in [
            #     "critic_loss",
            #     "critic_grad_norm",
            #     "td_error_abs",
            #     "q_taken_mean",
            #     "target_mean",
            # ]:
                # self.logger.log_stat(
                #     key, sum(critic_train_stats[key]) / ts_logged, t_env
                # )

            # self.logger.log_stat(
            #     "advantage_mean",
            #     (advantages * mask).sum().item() / mask.sum().item(),
            #     t_env,
            # )
            # self.logger.log_stat("code_loss", code_loss.item(), t_env)
            # self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            # self.logger.log_stat(
            #     "pi_max",
            #     (pi.max(dim=1)[0] * mask).sum().item() / mask.sum().item(),
            #     t_env,
            # )
            # self.log_stats_t = t_env

    def _train_critic(
        self, batch, rewards, terminated, actions, avail_actions, mask, bs, max_t
    ):
        # Optimise critic
        with th.no_grad():
            target_q_vals, _, _ = self.target_critic(batch, actions)
        # print('----------------------------------------------------------')
        # print('target_q_vals shape: ', target_q_vals.shape)
        # print('----------------------------------------------------------')
        # targets_taken = th.gather(target_q_vals, dim=3, index=actions).squeeze(3)
        targets_taken = target_q_vals.squeeze(3)
        # print('----------------------------------------------------------')
        # print('targets_taken shape: ', targets_taken.shape)
        # print('----------------------------------------------------------')

        if self.args.standardise_returns:
            targets_taken = targets_taken * th.sqrt(self.ret_ms.var) + self.ret_ms.mean

        targets = self.nstep_returns(rewards, mask, targets_taken, self.args.q_nstep)

        if self.args.standardise_returns:
            self.ret_ms.update(targets)
            targets = (targets - self.ret_ms.mean) / th.sqrt(self.ret_ms.var)

        running_log = {
            "critic_loss": [],
            "critic_grad_norm": [],
            "td_error_abs": [],
            "target_mean": [],
            "q_taken_mean": [],
        }

        # actions = actions[:, :-1]
        # print('----------------------------------------------------------')
        # print('actions shape: ', actions.shape)
        # print('----------------------------------------------------------')
        q_vals, _, _ = self.critic(batch, actions)
        q_vals = q_vals[:, :-1]
        q_taken = q_vals.squeeze(3)

        td_error = q_taken - targets.detach()
        masked_td_error = td_error

        loss = (masked_td_error**2).sum()
        self.critic_optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(
            self.critic_params, self.args.grad_norm_clip
        )
        self.critic_optimiser.step()

        running_log["critic_loss"].append(loss.item())
        running_log["critic_grad_norm"].append(grad_norm.item())
        mask_elems = mask.sum().item()
        running_log["td_error_abs"].append(
            (masked_td_error.abs().sum().item() / mask_elems)
        )
        running_log["q_taken_mean"].append((q_taken * mask).sum().item() / mask_elems)
        running_log["target_mean"].append((targets * mask).sum().item() / mask_elems)

        return q_vals, running_log

    def nstep_returns(self, rewards, mask, values, nsteps):
        nstep_values = th.zeros_like(values[:, :-1])
        # print('----------------------------------------------------------')
        # print('nstep_values shape: ', nstep_values.shape)
        # print('----------------------------------------------------------')
        for t_start in range(rewards.size(1)):
            nstep_return_t = th.zeros_like(values[:, 0])
            for step in range(nsteps + 1):
                t = t_start + step
                if t >= rewards.size(1):
                    break
                elif step == nsteps:
                    # nstep_return_t += self.args.gamma**step * values[:, t] * mask[:, t]
                    nstep_return_t += self.args.gamma**step * values[:, t]
                elif t == rewards.size(1) - 1 and self.args.add_value_last_step:
                    # nstep_return_t += self.args.gamma**step * rewards[:, t] * mask[:, t]
                    nstep_return_t += self.args.gamma**step * rewards[:, t]
                    nstep_return_t += self.args.gamma ** (step + 1) * values[:, t + 1]
                else:
                    # nstep_return_t += (
                    #     self.args.gamma ** (step) * rewards[:, t] * mask[:, t]
                    # )
                    # print('----------------------------------------------------------')
                    # print('rewards shape: ', rewards.shape)
                    # print('t = ', t)
                    # print('----------------------------------------------------------')

                    nstep_return_t += (
                        self.args.gamma ** (step) * rewards[:, t]
                    )
            # print('----------------------------------------------------------')
            # print('nstep_return_t shape: ', nstep_return_t.shape)
            # print('----------------------------------------------------------')
            nstep_values[:, t_start, :] = nstep_return_t
        return nstep_values

    def _update_targets_hard(self):
        self.target_critic.load_state_dict(self.critic.state_dict())

    def _update_targets_soft(self, tau):
        for target_param, param in zip(
            self.target_critic.parameters(), self.critic.parameters()
        ):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def cuda(self):
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        th.save(self.critic.state_dict(), "{}/critic.th".format(path))
        th.save(self.agent_optimiser.state_dict(), "{}/agent_opt.th".format(path))
        th.save(self.critic_optimiser.state_dict(), "{}/critic_opt.th".format(path))

    def load_models(self, path):
        self.mac.load_models(path)
        self.critic.load_state_dict(
            th.load(
                "{}/critic.th".format(path), map_location=lambda storage, loc: storage
            )
        )
        # Not quite right but I don't want to save target networks
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.agent_optimiser.load_state_dict(
            th.load(
                "{}/agent_opt.th".format(path),
                map_location=lambda storage, loc: storage,
            )
        )
        self.critic_optimiser.load_state_dict(
            th.load(
                "{}/critic_opt.th".format(path),
                map_location=lambda storage, loc: storage,
            )
        )
