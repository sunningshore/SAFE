import multiprocessing
import os
# from multiprocessing import Pool
# from time import sleep
# from random import randint
# from test_just_test1_swarm_contour_mue import *

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
def execute(process):
    os.system(f'python {process}')

#
# def task(id_):
#     for _ in range(10):
#         stime = randint(1, 5)
#         print(f"Task {id_}: Woke up. Now sleep {stime}")
#         sleep(stime)


if __name__ == '__main__':
    # freeze_support()
    decSigma = 1.0 # uniform
    decFactor = 1

    agent_num = 3 # 3, 5, 7, 10
    obs_num = 2
    filename = "src/main.py"
    fileconfigContinuous = "--env-config=gymma with env_args.continuous_actions=True" + " env_args.controlled_vehicles=" + str(agent_num) + " env_args.vehicles_count=" + str(obs_num) + " --force"
    fileconfigDiscrete = "--env-config=gymma with env_args.continuous_actions=False" + " env_args.controlled_vehicles=" + str(agent_num) + " env_args.vehicles_count=" + str(obs_num) + " --force"
    algo0 = "code"
    algo1 = "qmix"
    algo2 = "vdn"
    algo3 = "coma"
    algo4 = "maddpg"
    algo5 = "iql"
    algo6 = "mappo"

    all_processes0, all_processes1, all_processes2, all_processes3, all_processes4, all_processes5, all_processes6 = [], [], [], [], [], [], []
    for _ in range(3):
    # for _ in [0]: # 180.0 + idx * 8.0
    # for _ in [5, 6, 7, 8, 9]: # 180.0 - idx * 8.0
        all_processes0.append(filename + ' ' + str(_) + ' ' + algo0 + ' ' + str(decSigma) + ' ' + str(decFactor) + ' --config=' + algo0 + ' ' + fileconfigContinuous)
        all_processes1.append(filename + ' ' + str(_) + ' ' + algo1 + ' --config=' + algo1 + ' ' + fileconfigDiscrete)
        all_processes2.append(filename + ' ' + str(_) + ' ' + algo2 + ' --config=' + algo2 + ' ' + fileconfigDiscrete)
        all_processes3.append(filename + ' ' + str(_) + ' ' + algo3 + ' --config=' + algo3 + ' ' + fileconfigDiscrete)
        all_processes4.append(filename + ' ' + str(_) + ' ' + algo4 + ' --config=' + algo4 + ' ' + fileconfigDiscrete)
        all_processes5.append(filename + ' ' + str(_) + ' ' + algo5 + ' --config=' + algo5 + ' ' + fileconfigDiscrete)
        all_processes6.append(filename + ' ' + str(_) + ' ' + algo6 + ' --config=' + algo6 + ' ' + fileconfigDiscrete)

    # all_processes = all_processes1 + all_processes2
    # all_processes = all_processes3 + all_processes6
    all_processes =  all_processes0

    # all_processes = all_processes0 + all_processes1 + all_processes2
    # all_processes = all_processes3 + all_processes5 + all_processes6

    process_pool = multiprocessing.Pool(processes=9)
    process_pool.map(execute, all_processes)

    # pool = Pool()
    # try:
    #     # for i in range(1, 3):
    #     #     pool.apply_async(run, args=[i,])
    #     pool.apply_async(run, args=[i, ])
    # finally:
    #     pool.close()
    #     pool.join()

