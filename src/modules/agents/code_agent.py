# code adapted from https://github.com/wendelinboehmer/dcg

import torch
import torch.nn as nn
import torch.nn.functional as F


class CODEAgent(nn.Module):
    def __init__(self, input_shape, args):
        super(CODEAgent, self).__init__()
        self.args = args
        # print('----------------------------------------------------------')
        # print('args.n_actions: ', args.n_actions)
        # print('----------------------------------------------------------')
        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        if self.args.use_rnn:
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.n_actions)

    def init_hidden(self):
        # make hidden states on same device as model
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(self, inputs, hidden_state):
        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.args.hidden_dim)
        if self.args.use_rnn:
            h = self.rnn(x, h_in)
        else:
            h = F.relu(self.rnn(x))
        # a = F.tanh(self.fc2(h))
        a = torch.mul(F.tanh(self.fc2(h)), 1)
        # a = F.sigmoid(self.fc2(h))
        return a, h

