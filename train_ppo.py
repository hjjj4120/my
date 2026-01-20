import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter

from veh_env2 import vehEnv
from PPO.config import AgentConfig
from PPO.network import MlpPolicy
import datetime
import random
import os
import csv
import argparse
from scipy.io import savemat

from refs.path_factory import get_path_spec, list_path_ids
from refs.scenario_sampler import build_scenario_sets

def set_seed(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)


# Set a random seed
seed = 0
set_seed(seed)

device = torch.device("cpu")
TOTAL_EPISODES = 500


class Agent(AgentConfig):
    def __init__(self, dir, writer, rho_c=0, sph_enabled=False, np_eco=10, np_pro=30,
                 path_ids=None, path_seed=0, curriculum=False,
                 scenario_seed=0, scenario_train_set=1, scenario_eval_set=1,
                 rho_min=0.0, rho_max=0.0, x0_noise_std=0.0, eval_freq=None, episode_T=20):
        self.env = vehEnv(T=episode_T, rho=rho_c, sph_enabled=sph_enabled, np_eco=np_eco, np_pro=np_pro)
        self.env_test = vehEnv(T=episode_T, rho=rho_c, sph_enabled=sph_enabled, np_eco=np_eco, np_pro=np_pro)
        self.action_size = self.env.action_space
        self.policy_network = MlpPolicy(action_size=self.action_size).to(device)
        self.optimizer = optim.Adam(self.policy_network.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=self.k_epoch,
                                                   gamma=0.999)
        self.loss = 0
        self.writer = writer
        self.dir = dir
        self.criterion = nn.MSELoss()
        self.sph_enabled = sph_enabled
        if eval_freq is not None:
            self.eval_freq = int(eval_freq)
        self.path_ids = path_ids or [0]
        if 0 in self.path_ids:
            self.path_ids = [0] + [p for p in self.path_ids if p != 0]
        self.path_seed = path_seed
        self.curriculum = curriculum
        self.path_rng = np.random.RandomState(path_seed)
        self.train_scenarios, self.eval_scenarios = build_scenario_sets(
            scenario_seed, self.env.x0, scenario_train_set, scenario_eval_set,
            rho_min=rho_min, rho_max=rho_max, x0_noise_std=x0_noise_std
        )
        self.memory = {
            'state': [], 'action': [], 'reward': [], 'next_state': [], 'action_prob': [], 'terminal': [], 'count': 0,
            'advantage': [], 'td_target': torch.FloatTensor([])}

        if not os.path.isfile(dir + '/train_logs.csv'):
            with open(dir + '/train_logs.csv', mode='w') as csv_file:
                fieldnames = ['Model', 'Epochs', 'max_step', 'Training Return', 'Evaluation Return', "Evaluation Jmpc",
                              'Mean Error', 'Min_from_15t', 'Max_from_15t', 'action_freq',
                              'mean_solve_time_ms', 'p95_solve_time_ms', 'solve_fail_rate',
                              'path_id', 'split', 'scenario_id']
                if self.sph_enabled:
                    fieldnames += ['freq_hold', 'freq_eco', 'freq_pro']
                self.writer_csv = csv.DictWriter(csv_file, fieldnames=fieldnames)
                self.writer_csv.writeheader()

    def _active_path_ids(self, episode):
        if not self.curriculum or len(self.path_ids) == 1:
            return self.path_ids
        stage = max(1, TOTAL_EPISODES // len(self.path_ids))
        active_count = min(len(self.path_ids), 1 + (episode - 1) // stage)
        return self.path_ids[:active_count]

    def _sample_path_id(self, episode):
        active = self._active_path_ids(episode)
        if len(active) == 1:
            return active[0]
        return int(self.path_rng.choice(active))

    def train(self):
        episode = 0
        step = 0

        # A new episode
        for _ in range(TOTAL_EPISODES):
            start_step = step
            episode += 1
            episode_length = 0
            terminal = False
            path_id = self._sample_path_id(episode)
            scenario = self.train_scenarios[(episode - 1) % len(self.train_scenarios)]
            path_spec = get_path_spec(path_id, seed=self.path_seed, split="train")
            self.env.set_path_spec(path_spec, split="train")
            self.env.set_scenario(scenario)

            # Get initial state
            state = self.env.reset()
            current_state = state
            total_episode_reward = 0
            actions = []

            # do one episode
            while not terminal:
                step += 1
                episode_length += 1

                # choose an action
                prob_a = self.policy_network.pi(torch.FloatTensor(current_state).to(device))
                action = torch.distributions.Categorical(prob_a).sample().item()
                actions.append(action)

                # act
                state, reward, terminal, _ = self.env.step(action)
                new_state = state

                self.add_memory(current_state, action, reward, new_state, terminal, prob_a[action].item())

                current_state = new_state
                total_episode_reward += reward

                if terminal:
                    episode_length = step - start_step

                    # add logs
                    self.writer.add_scalar('Train/steps', episode_length, episode)
                    self.writer.add_scalar('Train/EpisodeReturns', total_episode_reward, episode)
                    self.writer.add_scalar('Train/action_ratio', sum(actions) / len(actions), episode)

                    self.finish_path(episode_length)

                    # do a test
                    if episode % self.eval_freq == 0:
                        eval_path_ids = self.path_ids
                        for eval_path_id in eval_path_ids:
                            for scenario in self.eval_scenarios:
                                path_spec = get_path_spec(eval_path_id, seed=self.path_seed, split="eval")
                                self.env_test.set_path_spec(path_spec, split="eval")
                                self.env_test.set_scenario(scenario)
                                state_test = self.env_test.reset()
                                terminal_test = False
                                test_steps = 0
                                rewards_test = 0
                                actions_test = []
                                solve_infos = []

                                # save logs
                                x = [state_test[0]]
                                rl = [state_test[2]]  # rl output
                                gt = [self.env_test.path_spec.ref_func(state_test[0])]
                                act = []
                                jmpcs = []

                                while not terminal_test:
                                    test_steps += 1
                                    prob_a_test = self.policy_network.pi(torch.FloatTensor(state_test).to(device))
                                    action_test = torch.distributions.Categorical(prob_a_test).sample().item()
                                    state_test, reward_test, terminal_test, (t, jmpc, info) = self.env_test.step(action_test)
                                    rewards_test += reward_test
                                    actions_test.append(action_test)
                                    solve_infos.append(info)

                                    act.append(action_test)
                                    x.append(state_test[0])
                                    rl.append(state_test[2])
                                    gt.append(self.env_test.path_spec.ref_func(state_test[0]))
                                    jmpcs.append(jmpc)

                                self.writer.add_scalar('Eval/steps', test_steps, episode)
                                self.writer.add_scalar('Eval/EpisodeReturns', rewards_test, episode)
                                self.writer.add_scalar('Eval/action_ratio', sum(actions_test) / len(actions_test), episode)

                                save_mat = {
                                    'act': act,
                                    'x': x,
                                    'rl': rl,
                                    'gt': gt,
                                    'jmpcs': jmpcs}
                                if not os.path.exists(self.dir + '/results'):
                                    os.mkdir(self.dir + '/results')

                                savemat(self.dir + '/results/ppo_results_{}.mat'.format(episode), save_mat)

                                max_step = len(rl)
                                eval_error = np.array(rl[:max_step]) - np.array(gt[:max_step])
                                mean_solve_time_ms, p95_solve_time_ms, solve_fail_rate = compute_solve_metrics(solve_infos)
                                if self.sph_enabled:
                                    freq_hold = actions_test.count(0) / len(actions_test)
                                    freq_eco = actions_test.count(1) / len(actions_test)
                                    freq_pro = actions_test.count(2) / len(actions_test)

                                with open(self.dir + '/train_logs.csv', 'a+', newline='') as write_obj:
                                    csv_writer = csv.writer(write_obj)
                                    try:
                                        row = ['PPO', episode, max_step, '{:.3f}'.format(total_episode_reward),
                                               '{:.3f}'.format(rewards_test), '{:.3f}'.format(sum(jmpcs)),
                                               '{:.3f}'.format(np.mean(np.absolute(eval_error))),
                                               '{:.3f}'.format(np.min(eval_error[15:])),
                                               '{:.3f}'.format(np.max(eval_error[15:])),
                                               '{:.3f}'.format(sum(actions_test) / len(actions_test)),
                                               '{:.3f}'.format(mean_solve_time_ms),
                                               '{:.3f}'.format(p95_solve_time_ms),
                                               '{:.3f}'.format(solve_fail_rate),
                                               eval_path_id, 'eval', scenario.scenario_id]
                                        if self.sph_enabled:
                                            row += ['{:.3f}'.format(freq_hold),
                                                    '{:.3f}'.format(freq_eco),
                                                    '{:.3f}'.format(freq_pro)]
                                        csv_writer.writerow(row)
                                    except:
                                        row = ['PPO', episode, max_step, '{:.3f}'.format(total_episode_reward),
                                               '{:.3f}'.format(rewards_test), '{:.3f}'.format(sum(jmpcs)),
                                               '{:.3f}'.format(np.mean(np.absolute(eval_error))),
                                               '{:.3f}'.format(np.min(eval_error)), '{:.3f}'.format(np.max(eval_error)),
                                               '{:.3f}'.format(sum(actions_test) / len(actions_test)),
                                               '{:.3f}'.format(mean_solve_time_ms),
                                               '{:.3f}'.format(p95_solve_time_ms),
                                               '{:.3f}'.format(solve_fail_rate),
                                               eval_path_id, 'eval', scenario.scenario_id]
                                        if self.sph_enabled:
                                            row += ['{:.3f}'.format(freq_hold),
                                                    '{:.3f}'.format(freq_eco),
                                                    '{:.3f}'.format(freq_pro)]
                                        csv_writer.writerow(row)

                    self.env.reset()
                    break

            if episode % self.update_freq == 0:
                for _ in range(self.k_epoch):
                    self.update_network()

        self.env.close()

    def update_network(self):
        # get ratio
        pi = self.policy_network.pi(torch.FloatTensor(self.memory['state']).to(device))
        new_probs_a = torch.gather(pi, 1, torch.tensor(self.memory['action']))
        old_probs_a = torch.FloatTensor(self.memory['action_prob'])
        ratio = torch.exp(torch.log(new_probs_a) - torch.log(old_probs_a))

        # surrogate loss
        surr1 = ratio * torch.FloatTensor(self.memory['advantage'])
        surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * torch.FloatTensor(self.memory['advantage'])
        pred_v = self.policy_network.v(torch.FloatTensor(self.memory['state']).to(device))
        v_loss = 0.5 * (pred_v - self.memory['td_target']).pow(2)  # Huber loss
        entropy = torch.distributions.Categorical(pi).entropy()
        entropy = torch.tensor([[e] for e in entropy])
        self.loss = (-torch.min(surr1, surr2) + self.v_coef * v_loss - self.entropy_coef * entropy).mean()

        self.optimizer.zero_grad()
        self.loss.backward()
        self.optimizer.step()
        self.scheduler.step()

    def add_memory(self, s, a, r, next_s, t, prob):
        if self.memory['count'] < self.memory_size:
            self.memory['count'] += 1
        else:
            self.memory['state'] = self.memory['state'][1:]
            self.memory['action'] = self.memory['action'][1:]
            self.memory['reward'] = self.memory['reward'][1:]
            self.memory['next_state'] = self.memory['next_state'][1:]
            self.memory['terminal'] = self.memory['terminal'][1:]
            self.memory['action_prob'] = self.memory['action_prob'][1:]
            self.memory['advantage'] = self.memory['advantage'][1:]
            self.memory['td_target'] = self.memory['td_target'][1:]

        self.memory['state'].append(s)
        self.memory['action'].append([a])
        self.memory['reward'].append([r])
        self.memory['next_state'].append(next_s)
        self.memory['terminal'].append([1 - t])
        self.memory['action_prob'].append(prob)

    def finish_path(self, length):
        state = self.memory['state'][-length:]
        reward = self.memory['reward'][-length:]
        next_state = self.memory['next_state'][-length:]
        terminal = self.memory['terminal'][-length:]

        td_target = torch.FloatTensor(reward) + \
                    self.gamma * self.policy_network.v(torch.FloatTensor(next_state)) * (torch.FloatTensor(terminal))
        delta = td_target - self.policy_network.v(torch.FloatTensor(state))
        delta = delta.detach().numpy()

        # get advantage
        advantages = []
        adv = 0.0
        for d in delta[::-1]:
            adv = self.gamma * self.lmbda * adv + d[0]
            advantages.append([adv])
        advantages.reverse()

        if self.memory['td_target'].shape == torch.Size([1, 0]):
            self.memory['td_target'] = td_target.data
        else:
            self.memory['td_target'] = torch.cat((self.memory['td_target'], td_target.data), dim=0)
        self.memory['advantage'] += advantages


def compute_solve_metrics(solve_infos):
    solve_times = []
    solve_failures = 0
    for info in solve_infos:
        if info is None:
            continue
        solve_time = info.get("solve_time_ms")
        if solve_time is None:
            continue
        solve_times.append(solve_time)
        if info.get("solve_ok", 1) == 0:
            solve_failures += 1

    if solve_times:
        mean_solve_time_ms = float(np.mean(solve_times))
        p95_solve_time_ms = float(np.percentile(solve_times, 95))
        solve_fail_rate = float(solve_failures / len(solve_times))
    else:
        mean_solve_time_ms = 0.0
        p95_solve_time_ms = 0.0
        solve_fail_rate = 0.0
    return mean_solve_time_ms, p95_solve_time_ms, solve_fail_rate


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train PPO agent')
    parser.add_argument('--episodes', type=int, default=TOTAL_EPISODES,
                        help='number of training episodes')
    parser.add_argument('--seed', type=int, default=seed,
                        help='random seed')
    parser.add_argument('--rho', type=float, default=0,
                        help='environment rho parameter')
    parser.add_argument('--run_dir', type=str, default=None,
                        help='output directory for logs/results')
    parser.add_argument('--sph', type=int, default=0,
                        help='enable SPH mode (0/1)')
    parser.add_argument('--np_eco', type=int, default=10,
                        help='SPH eco horizon')
    parser.add_argument('--np_pro', type=int, default=30,
                        help='SPH pro horizon')
    parser.add_argument('--path_id', type=int, default=0,
                        help='path id')
    parser.add_argument('--path_mix', type=str, default=None,
                        help='comma-separated list of path ids')
    parser.add_argument('--curriculum', type=int, default=0,
                        help='enable path curriculum (0/1)')
    parser.add_argument('--path_seed', type=int, default=0,
                        help='path seed')
    parser.add_argument('--eval_freq', type=int, default=AgentConfig.eval_freq,
                        help='evaluation frequency (episodes)')
    parser.add_argument('--episode_T', type=int, default=20,
                        help='episode length (seconds)')
    parser.add_argument('--scenario_seed', type=int, default=0,
                        help='scenario seed')
    parser.add_argument('--scenario_train_set', type=int, default=1,
                        help='number of train scenarios')
    parser.add_argument('--scenario_eval_set', type=int, default=1,
                        help='number of eval scenarios')
    parser.add_argument('--rho_min', type=float, default=0.0,
                        help='scenario rho min')
    parser.add_argument('--rho_max', type=float, default=0.0,
                        help='scenario rho max')
    parser.add_argument('--x0_noise_std', type=float, default=0.0,
                        help='scenario x0 noise std')
    args = parser.parse_args()

    set_seed(args.seed)
    TOTAL_EPISODES = args.episodes
    rho_c = args.rho
    if args.run_dir:
        dir_name = args.run_dir
    else:
        dir_name = 'runs/PPO' + '_rho_' + str(rho_c) \
                   + '_t_' + datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    writer = SummaryWriter(log_dir=dir_name)

    if args.path_mix:
        path_ids = [int(p.strip()) for p in args.path_mix.split(",") if p.strip() != ""]
    else:
        path_ids = [args.path_id]
    for path_id in path_ids:
        if path_id not in list_path_ids():
            raise ValueError("Invalid path_id: %s" % path_id)

    agent = Agent(dir_name, writer, rho_c, sph_enabled=bool(args.sph),
                  np_eco=args.np_eco, np_pro=args.np_pro,
                  path_ids=path_ids, path_seed=args.path_seed,
                  curriculum=bool(args.curriculum),
                  scenario_seed=args.scenario_seed,
                  scenario_train_set=args.scenario_train_set,
                  scenario_eval_set=args.scenario_eval_set,
                  rho_min=args.rho_min, rho_max=args.rho_max,
                  x0_noise_std=args.x0_noise_std, eval_freq=args.eval_freq,
                  episode_T=args.episode_T)
    agent.train()
