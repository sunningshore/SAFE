import torch as th
import torch.nn as nn
import torch.nn.functional as F
from sympy.abc import sigma
import numpy as np
import os

class CODECritic(nn.Module):
    def __init__(self, scheme, args):
        super(CODECritic, self).__init__()

        self.args = args
        self.n_actions = args.n_actions
        self.n_agents = args.n_agents

        input_shape = self._get_input_shape(scheme)
        # print('----------------------------------------------------------')
        # print('input_shape: ', input_shape)
        # print('hidden_dim: ', args.hidden_dim)
        # print('----------------------------------------------------------')

        self.output_type = "q"

        # Set up network layers
        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc3 = nn.Linear(args.hidden_dim, 1)

    def forward(self, batch, actions, t=None):
        inputs, inputs_op, inputs_op_dec = self._build_inputs(batch, actions, t=t)
        # print('----------------------------------------------------------')
        # print('inputs: ', inputs.shape)
        # print('inputs_op: ', inputs_op.shape)
        # print('inputs_op_dec: ', inputs_op_dec.shape)
        # print('----------------------------------------------------------')

        x = F.relu(self.fc1(inputs))
        x = F.relu(self.fc2(x))
        q = self.fc3(x)

        x = F.relu(self.fc1(inputs_op))
        x = F.relu(self.fc2(x))
        q_op = self.fc3(x)

        x = F.relu(self.fc1(inputs_op_dec))
        x = F.relu(self.fc2(x))
        q_op_dec = self.fc3(x)
        return q, q_op, q_op_dec

    def _build_inputs(self, batch, actions, t=None):
        # print('batch: ', batch)
        bs = batch.batch_size
        max_t = batch.max_seq_length if t is None else 1
        ts = slice(None) if t is None else slice(t, t+1)
        inputs = []
        # On policy inputs
        inputs_op = []
        # Deceiving inputs
        inputs_op_dec = []
        decFactor = int(self.args.decFactor) # 10
        decSigma = float(self.args.decSigma) # 0.1
        # state
        inputs.append(batch["state"][:, ts].unsqueeze(2).repeat(1, 1, self.n_agents, 1))
        inputs_op.append(batch["state"][:, ts].unsqueeze(2).repeat(1, 1, self.n_agents, 1))
        inputs_op_dec.append(batch["state"][:, ts].unsqueeze(2).repeat(decFactor, 1, self.n_agents, 1))

        # observation
        if self.args.obs_individual_obs:
            inputs.append(batch["obs"][:, ts])
            inputs_op.append(batch["obs"][:, ts])
            inputs_op_dec.append(batch["obs"][:, ts].repeat(decFactor, 1))

        actions_ = batch["actions"][:, ts].view(bs, max_t, 1, -1)
        actions_repeated = actions_.repeat(1, 1, self.n_agents, 1)
        ######################### delete for centralized q ############################################
        agent_mask = (1 - th.eye(self.n_agents, device=batch.device))
        agent_mask = agent_mask.view(-1, 1).repeat(1, self.n_actions).view(self.n_agents, -1)
        ###############################################################################
        # inputs.append(actions_repeated*agent_mask.unsqueeze(0).unsqueeze(0))
        inputs.append(actions_repeated.unsqueeze(0).unsqueeze(0))


        actions_op = actions[:, ts].view(bs, max_t, 1, -1)
        actions_op_repeated = actions_op.repeat(1, 1, self.n_agents, 1)
        # inputs_op.append(actions_op_repeated*agent_mask.unsqueeze(0).unsqueeze(0))
        inputs_op.append(actions_op_repeated.unsqueeze(0).unsqueeze(0))

        # print('----------------------------------------------------------')
        # print('batch["actions"] shape: ', batch["actions"].shape)
        # print('actions_ shape: ', actions_.shape)
        # print('actions_repeated shape: ', actions_repeated.shape)
        # print('----------------------------------------------------------')

        # actions_deceive =[]
        # for _ in range(self.n_agents):
        #     for __ in range(max_t):
        #         default_action = th.mean(actions_op[:, __, :, _], dim=0)
        #         replace_action = th.clip(th.normal(default_action.detach()[0], decSigma, size=(decFactor, 1, 1, 1)), -1, 1)
        #         # print('replace_action: ', replace_action.shape)
        #         actions_deceive.append(replace_action)
        # actions_deceive = th.vstack(actions_deceive)
        # actions_deceive = actions_deceive.view(decFactor, max_t, 1, self.n_agents)
        # actions_deceive = actions_deceive.repeat(bs, 1, self.n_agents, 1).to(device='cuda:0')

        # print('actions_deceive: ', actions_deceive.device)

        if decSigma == 0:
            actions_repeated = actions_op.repeat(decFactor, 1, self.n_agents, 1)
            actions_deceive = actions_repeated.clone()
            for _ in range(self.n_agents):
                actions_deceive[:, :, _, _] = th.rand(bs * decFactor, max_t)
        else:
            # actions_repeated = actions_op.repeat(decFactor, 1, self.n_agents, 1)
            # actions_deceive = actions_repeated.clone()
            # for _ in range(self.n_agents):
            #     actions_deceive[:, :, _, _] = th.clip(th.normal(0, decSigma, size=(bs * decFactor, max_t)), -1, 1)

            save_path = '/home/' + os.environ['USERNAME'] + '/Documents/Scripts/epymarl-main/results/'

            actions_deceive = []
            for _ in range(self.n_agents):
                actions_deceive_agent = [th.tensor(1992.0309)]
                filename = save_path + "sampled_action_agent_" + str(_) + ".csv"
                f = open(filename, 'a')

                agent_action = actions_op[:, :, :, _]
                # print('----------------------------------------------------------')
                # print('agent: ', _)
                # print('agent_action shape: ', agent_action.shape)
                # print('----------------------------------------------------------')
                for __ in range(max_t):
                    # print('step: ', __)
                    batch_action = actions_op[:, __, :, _]
                    logis, bins = th.histogram(batch_action.detach().cpu(), bins=10, range=(-1., 1.))
                    prob = th.nn.functional.softmax(logis.double(), dim=0)
                    # print('----------------------------------------------------------')
                    # print('logis: ', logis)
                    # print('bins: ', bins)
                    # print('prob: ', prob)
                    # print('----------------------------------------------------------')
                    replace_action = th.tensor(np.random.choice(bins[0:-1].cpu(), size=[decFactor*bs, 1], replace=True, p=prob.cpu()))
                    # for ___ in range(bs):
                    #     # print('index: ', ___)
                    #     default_action = batch_action[___, :]
                    #     # print('----------------------------------------------------------')
                    #     # print('batch_action shape: ', batch_action.shape)
                    #     # print('default_action shape: ', default_action.shape)
                    #     # print('----------------------------------------------------------')
                    #     # print('----------------------------------------------------------')
                    #     # replace_action = th.clip(th.normal(default_action.detach()[0], decSigma, size=(decFactor, 1, 1, 1)), -1, 1)
                    #     # replace_action = th.mean(batch_action.detach())
                    #     # print('----------------------------------------------------------')
                    #     uniq_elements, counts = th.unique(batch_action.detach(), return_inverse=True)
                    #     count_max_ind = th.argmax(counts)
                    #     most_frequent_action = batch_action.detach()[count_max_ind]
                    #     replace_action = most_frequent_action
                    #     # print('----------------------------------------------------------')
                    #     # uniq = np.unique_counts(batch_action.detach().cpu())
                    #     # count_max_ind = np.argmax(uniq.counts)
                    #     # most_frequent_action = uniq.values[count_max_ind]
                    #     # replace_action = th.tensor(most_frequent_action)
                    #     # replace_action = th.tensor([-1, 0, 1])
                    #     # print('------------------------------------------------------------------------')
                    #     # print('replace_action: ', replace_action.shape)
                    #     # print('------------------------------------------------------------------------')
                    actions_deceive_agent.append(th.mean(replace_action).squeeze().detach().cpu())
                    actions_deceive.append(replace_action)
                # print('------------------------------------------------------------------------')
                # print('actions_deceive_agent: ', actions_deceive_agent[1].shape)
                # [print(element.shape) for element in actions_deceive_agent]
                # print('------------------------------------------------------------------------')
                [np.savetxt(f, np.array([element]), delimiter=' ', fmt='%10.8f') for element in actions_deceive_agent]
                f.close()
            # print('actions_deceive: ', len(actions_deceive))
            # print('------------------------------------------------------------------------')
            actions_deceive = th.vstack(actions_deceive)
            actions_deceive = actions_deceive.view(decFactor*bs, max_t, 1, self.n_agents)
            actions_deceive = actions_deceive.repeat(1, 1, self.n_agents, 1).to(device='cuda:0')

        inputs_op_dec.append(actions_deceive)

        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch["actions"][:, 0:1]).view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1))
                inputs_op.append(th.zeros_like(actions[:, 0:1]).view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1))
                inputs_op_dec.append(th.zeros_like(batch["actions"][:, 0:1]).view(bs, max_t, 1, -1).repeat(decFactor, 1, self.n_agents, 1))
            elif isinstance(t, int):
                inputs.append(batch["actions"][:, slice(t-1, t)].view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1))
                inputs_op.append(actions[:, slice(t-1, t)].view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1))
                inputs_op_dec.append(batch["actions"][:, slice(t-1, t)].view(bs, max_t, 1, -1).repeat(decFactor, 1, self.n_agents, 1))
            else:
                last_actions = th.cat([th.zeros_like(batch["actions"][:, 0:1]), batch["actions"][:, :-1]], dim=1)
                last_actions = last_actions.view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1)
                last_actions_op = th.cat([th.zeros_like(actions[:, 0:1]), actions[:, :-1]], dim=1)
                last_actions_op = last_actions_op.view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1)
                last_actions_op_dec = th.cat([th.zeros_like(batch["actions"][:, 0:1]), batch["actions"][:, :-1]], dim=1)
                last_actions_op_dec = last_actions_op_dec.view(bs, max_t, 1, -1).repeat(decFactor, 1, self.n_agents, 1)
                inputs.append(last_actions)
                inputs_op.append(last_actions_op)
                inputs_op_dec.append(last_actions_op_dec)

        # # actions (masked out by agent)
        # actions = batch["actions_onehot"][:, ts].view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1)
        # agent_mask = (1 - th.eye(self.n_agents, device=batch.device))
        # agent_mask = agent_mask.view(-1, 1).repeat(1, self.n_actions).view(self.n_agents, -1)
        # inputs.append(actions * agent_mask.unsqueeze(0).unsqueeze(0))

        # # last actions
        # if self.args.obs_last_action:
        #     if t == 0:
        #         inputs.append(th.zeros_like(batch["actions_onehot"][:, 0:1]).view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1))
        #     elif isinstance(t, int):
        #         inputs.append(batch["actions_onehot"][:, slice(t-1, t)].view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1))
        #     else:
        #         last_actions = th.cat([th.zeros_like(batch["actions_onehot"][:, 0:1]), batch["actions_onehot"][:, :-1]], dim=1)
        #         last_actions = last_actions.view(bs, max_t, 1, -1).repeat(1, 1, self.n_agents, 1)
        #         inputs.append(last_actions)

        if self.args.obs_agent_id:
            inputs.append(th.eye(self.n_agents, device=batch.device).unsqueeze(0).unsqueeze(0).expand(bs, max_t, -1, -1))
            inputs_op.append(th.eye(self.n_agents, device=batch.device).unsqueeze(0).unsqueeze(0).expand(bs, max_t, -1, -1))
            inputs_op_dec.append(th.eye(self.n_agents, device=batch.device).unsqueeze(0).unsqueeze(0).expand(bs, max_t, -1, -1).repeat(decFactor, 1, 1, 1))

        inputs = th.cat([x.reshape(bs, max_t, self.n_agents, -1) for x in inputs], dim=-1)
        inputs_op = th.cat([x.reshape(bs, max_t, self.n_agents, -1) for x in inputs_op], dim=-1)
        inputs_op_dec = th.cat([x.reshape(bs*decFactor, max_t, self.n_agents, -1) for x in inputs_op_dec], dim=-1)

        # print('----------------------------------------------------------')
        # print('inputs shape: ', inputs.shape)
        # print('inputs_op shape: ', inputs_op.shape)
        # print('inputs_op_dec shape: ', inputs_op_dec.shape)
        # print('----------------------------------------------------------')
        return inputs, inputs_op, inputs_op_dec

    def _get_input_shape(self, scheme):
        # state
        input_shape = scheme["state"]["vshape"]
        # observation
        if self.args.obs_individual_obs:
            input_shape += scheme["obs"]["vshape"]
        # actions
        input_shape += scheme["actions"]["vshape"][0] * self.n_agents
        # last action
        if self.args.obs_last_action:
            input_shape += scheme["actions"]["vshape"][0] * self.n_agents
        # agent id
        if self.args.obs_agent_id:
            input_shape += self.n_agents
        return input_shape
