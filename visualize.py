import argparse
from collections import deque

import torch
import torch.nn.functional as F
from torch.autograd import Variable

from envs import create_atari_env
from model import ActorCritic

parser = argparse.ArgumentParser(description='A3C Visalise trained model')
parser.add_argument('--seed', type=int, default=1, metavar='S',
                    help='random seed (default: 1)')
parser.add_argument('--env-name', default='PongDeterministic-v4', metavar='ENV',
                    help='environment to train on (default: PongDeterministic-v4)')
parser.add_argument('--model_path', default='saved_model.pth', metavar='MP',
                    help='Path to saved model')
if __name__ == '__main__':
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    env = create_atari_env(args.env_name)
    env.seed(args.seed)

    model = ActorCritic(env.observation_space.shape[0], env.action_space)

    model.eval()

    state = env.reset()

    # a quick hack to prevent the agent from stucking
    actions = deque(maxlen=100)
    model.load_state_dict(torch.load(args.model_path))
    cx = Variable(torch.zeros(1, 256), volatile=True)
    hx = Variable(torch.zeros(1, 256), volatile=True)

    while True:
        env.render()
        state = torch.from_numpy(state)
        cx = Variable(cx.data, volatile=True)
        hx = Variable(hx.data, volatile=True)

        value, logit, (hx, cx) = model(
            (Variable(state.unsqueeze(0), volatile=True), (hx, cx)))
        prob = F.softmax(logit)
        action = prob.max(1)[1].data.numpy()

        state, reward, done, _ = env.step(action[0, 0])

        # a quick hack to prevent the agent from stucking
        actions.append(action[0, 0])
        if actions.count(actions[0]) == actions.maxlen:
            state = env.reset()

        if done:
            state = env.reset()
