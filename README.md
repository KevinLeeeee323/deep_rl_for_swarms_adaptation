# Deep RL for Swarm Systems
This repository contains the codebase for the paper "Deep Reinforcement Learning for Swarm Systems". The code for TRPO is based on the OpenAI Baselines and the environment structure is inspired by OpenAI's multi-agent particle environments.

https://github.com/openai/baselines/

https://github.com/openai/multiagent-particle-envs/

## Linux MAPPO（`codex/mappo-linux`）

本分支从 Windows 训练分支 `origin/codex/mappo-windows` 的 `2516542` 创建。
之前的聊天「代码续训等工程调整以及问答」已保存至
[`docs/history/windows-training-chat.json`](docs/history/windows-training-chat.json)：
包含 39 个回合中读取到的用户和助手消息，来源链接和保存范围也记录在 JSON 内；
不包含工具执行过程、终端输出和内部推理，不是原始会话文件的完整导出。
实验沿革和结果仍见 [`TrainingLog.md`](TrainingLog.md)。

### 2026-12-10：迁入 hdy_lzc / RTX 4090 D

当前目录由 `3090:/home/hdy/deep_rl_for_swarms_adaptation` 迁入
`/home/lzc/deep_rl_for_swarms_adaptation`。下文 2026-12-03/04 的 Linux 验证与性能数据
是在 3090 上测得，不能视为这台 4090 D 的性能。

已用 `conda-pack --dest-prefix` 迁入并修正两套环境的绝对路径，重新安装本地可编辑包：
CPU 使用 `.venv/bin/python`（Python 3.7.16 / TensorFlow 1.15.5），GPU 使用
`.venv-gpu/bin/python`（Python 3.8.20 / NVIDIA TensorFlow 1.15.5+nv22.12）。
直接使用这些入口即可，不依赖本机安装 Conda。两套环境的 `pip check` 均通过，
各通过 62 项 MAPPO 测试；测试套件按设计使用 CPU，另在真实 GPU 上完成双环境
16 步续训、41 个模型/Adam 变量的初始恢复核对及双进程、2 场景评测。
这只是运行验证，未重测历史模型排名，未启动长期训练。
结果见 [`docs/verification/local-migration-20261210.json`](docs/verification/local-migration-20261210.json)。

3090 的 23 份 Codex 会话记录（含主聊天、归档、附属对话及审查记录）已合并到
本机 `~/.codex`，工具记录与历史消息保留，运行目录已修正。
本机副本使用独立聊天 ID，原聊天仍保留在 3090；新旧 ID 对照见
`logs/migration-3090-20261210/chat-id-map.json`。
主聊天入口为[创建 Linux 适配分支](codex://threads/01a2603d-13d9-7c23-85a9-1983af1fe5a7)、
[规划提升捕获成功率](codex://threads/01a2603d-13d9-7a9f-9ecc-0559a131dba4)、
[和ldj的结果对比](codex://threads/01a2603d-13d9-7636-b9e6-d63ff842fd92)、
[修复 NVIDIA 驱动通信故障](codex://threads/01a2603d-13d9-76bf-bc73-3cc174b50b07)。
已验证本机历史列表和消息读取；App 的项目分组未自动绑定，入口不影响本机记录读取。
当前聊天与登录配置保留；源端未发送草稿/队列只备份，不在本机激活。
原始备份、本机导入前备份与本次日志均在 `logs/migration-3090-20261210/`，被 Git 忽略。

原消融实验套件保持原样，本机续跑副本位于
`runs/update_ablation_migrated/20261208_090600_751456/`。
副本已修正配置和报告中的路径，核对训练代码/起点指纹，并验证 A/B/C_seed1 的
既有评测缓存可复用；这些结果仍来自 3090。
D_seed1 的不完整 run 已保留到副本的 `_interrupted/D_seed1_from_3090/`。
先预览续跑命令：

```bash
bash scripts/run_mappo_update_ablation.sh \
  --resume runs/update_ablation_migrated/20261208_090600_751456 \
  --evaluation-workers 8 --dry-run
```

确认需要正式运行时去掉 `--dry-run`。编排会复用已完成的 A/B/C_seed1，
从共同起点 1954720 重跑 D_seed1，随后完成剩余训练种子，共剩 9 个 run。
它不会接着 D_seed1 的部分采样状态继续。

迁移前两台机器都处于 `91c0d07`，GitHub 的 `origin/codex/mappo-linux` 为 `20f19fa`，
没有双方独有提交或合并冲突。两边已设置仓库级 `pull.ff=only`、`fetch.prune=true`、
`push.default=simple`。本机后续开发使用 `codex/mappo-linux-hdy-lzc`，
3090 保留 `codex/mappo-linux`，避免同名分支各自提交后分叉；本次没有推送到 GitHub。
本机新增 `server-3090` remote，可用 `git fetch server-3090` 获取服务器提交。
两边同时开发时使用各自的 `codex/` 分支，通过共同远端合并；
同步已有分支先 `git fetch`，再 `git pull --ff-only`，不要用 rsync 覆盖 `.git`。

### 安装与启动

支持 Linux x86_64、Python 3.7.16、TensorFlow 1.15.5 的 CPU 运行。
继续使用 TensorFlow 1 的图和变量命名，以恢复原来的 actor、critic 和 Adam 状态。
CPU 依赖清单用于 Python 3.7；下文的 GPU 环境采用专用 Python 3.8 构建。
两种环境都保留 TensorFlow 1 的 `tf.contrib` 接口。
依赖版本见 [`requirements-linux.txt`](requirements-linux.txt)，完整验证环境另存为
[`requirements-linux.lock.txt`](requirements-linux.lock.txt)。

在仓库根目录执行（需要已安装 Conda）：

```bash
conda env create --prefix ./.venv --file environment-linux.yml
./.venv/bin/python -m pip install --no-deps -e .
./.venv/bin/python -m pip check
```

如果已经有隔离的 Python 3.7 环境，也可以在该环境中安装：

```bash
python -m pip install -r requirements-linux.lock.txt
python -m pip install --no-deps -e .
```

本次 Linux 依赖针对 MAPPO；TRPO 的 MPI 工具链需要另外安装，未纳入本次验证。
`setup.py` 在 Linux 上读取此依赖清单，不再安装 2018 年整套旧版本或强制安装 MPI。

先查看长训练命令，然后按需启动：

```bash
bash scripts/train_mappo_long.sh --dry-run
bash scripts/train_mappo_long.sh --num-timesteps 2000000 --minibatch-steps 1024 \
  --entropy-coef 0.01 --entropy-coef-schedule cosine --min-entropy-coef 0.001
```

除自动评测进程数外，脚本默认与原 Windows 长训练脚本一致：1024 万环境步，种子 1，
rollout/minibatch/epochs 为 2048/64/5，学习率余弦下降 `3e-4 → 1e-5`，
熵系数固定 0.001、奖金 1、关闭回放；每 10 万步监控、5 万步保存，
训练后按 20 万步间隔复评。脚本后的 Python 参数覆盖相应默认值，
`--no-test` 跳过训练后的批量复评，`--help` 查看参数。
Linux 自动评测默认最多 32 个进程，并受当前进程的 CPU affinity 限制；
Windows 默认仍最多 8 个。`--test-workers` / `--workers` 可显式覆盖。

两个 `.sh` 入口默认使用仓库 `.venv/bin/python`，可通过 `MAPPO_PYTHON` 指定其他环境。
从其他目录调用也会先切换到仓库根目录。脚本设置无桌面绘图 `MPLBACKEND=Agg`、
CPU 设备及数值库线程数；已有环境变量优先。日志写入 `logs/`，训练结果写入 `runs/`，
训练失败会保留日志并返回非零退出码。

直接调用 Python 入口时，在无桌面服务器上可以先设置 `export MPLBACKEND=Agg`。
默认训练和算法参数延续 Windows 版本，迁移本身不更改奖励、网络或评测协议。

### 已保存的 Windows 实验、续训与独立评测

原 Windows 训练资料已复制到当前工作目录的 `runs/`，来源也已记录在
[`AGENTS.md`](AGENTS.md)。本机现有资料包括：

| 位置 | 来源与内容 |
| --- | --- |
| `runs/20261123_*` 至 `runs/20261202_*` 的时间戳目录 | Windows 上的基线训练、续训、长训练和对应评测记录 |
| `runs/capture_bonus_experiments/bonus_10/`、`bonus_100/` | Windows 上的捕获奖金对照实验，内部 run 时间戳为 20261203 |
| `runs/experiment_suites/20261202_230604_979830/` | Windows 上的 A/C/D 对照、1000 场景比较和从头训练实验套件 |
| `runs/linux_smoke/` | Linux 适配时新生成的短训练与评测验证记录 |

上述 Windows 目录中的配置、模型及历史报告可在本机读取，无需再次复制。
`runs/` 仍被 Git 忽略：资料保存在当前机器，其他机器仅检出分支不会获得这些文件。
以后迁移到其他机器时，应复制所需 run 的 `config.json`、`checkpoints.json`、
数字步数目录中的 `model.index`、`model.data-*`、`model.meta`，以及需复用的场景和报告。
清单中的 Windows 分隔符和旧绝对检查点路径会定位到新 run 内的数字步数目录。
工具优先使用仍可读取的场景文件，否则查找 run 内已复制的 `test/*/scenarios.json`。
自定义场景若没有复制，应通过 `--test-scenarios` 显式指定新位置。

```bash
checkpoint=runs/20261201_191914_301097_200000steps/1454720
./.venv/bin/python -m deep_rl_for_swarms.mappo_tools resume "$checkpoint" \
  --additional-timesteps 500000 --seed 1 --minibatch-steps 64 \
  --learning-rate 5e-5 --learning-rate-schedule cosine --min-learning-rate 1e-5 \
  --entropy-coef 0.001 --capture-bonus 10 --replay-mode none \
  --test-workers 8 --note "Linux：1454720起点，奖金10，追加50万步"

./.venv/bin/python -m deep_rl_for_swarms.mappo_tools test "$checkpoint" \
  --test-seed 40000 --test-episodes 1000 --workers 8
./.venv/bin/python -m deep_rl_for_swarms.mappo_tools test-all 'runs/<run目录>' --workers 8
```

续训重新开始本次预算对应的学习率/熵系数调度，需显式设置想要的起止值。
环境随机流重新开始，不是恢复采样器状态的逐位断点续跑。
Windows 记录中的 `1454720` 在 1000 场景上为 60.9%；奖金 +10 的 `1954720`
在 200 场景上为 70.5%，仍待 1000 场景复评。这些是历史结果，不是 Linux 重测结果。

原 A/C/D、两次 1000 场景复评和 200 万步从头训练的六阶段编排可直接运行：

```bash
bash scripts/run_mappo_experiments.sh --dry-run
bash scripts/run_mappo_experiments.sh --workers 8
bash scripts/run_mappo_experiments.sh --resume 'runs/experiment_suites/<时间戳>'
```

此编排需要原来的起点检查点、B 组完整报告和 1000 场景基线报告。
2026-12-03 已使用本机迁入的 Windows 资料通过 `--dry-run` 预检，并生成六阶段命令；
未启动训练或复评。其他机器缺少输入时会在预检时报出。
所有子任务和失败后补评测都使用启动编排的同一个 Python，不依赖 PowerShell。
六阶段套件的 `state.json` 含绝对工作路径，应在 Linux 上新建套件；
`--resume` 用于本机同一路径的套件，不直接恢复 Windows 的编排状态。

### 验证

```bash
MPLBACKEND=Agg ./.venv/bin/python -m unittest discover -s tests -p 'test_mappo*.py'
```

覆盖真实小步训练、全部模型/Adam 变量恢复、累计步数与配置继承、
复制后 Windows 路径的检查点恢复，以及 spawn 多进程和串行评测结果一致性。
2026-12-03 本机验证：**50 项测试通过**；Bash 入口完成 16 步真实训练，
随后使用 2 个进程对 2 个检查点各评测 2 个场景；`pip check` 通过。
具体验证范围见 [`docs/verification/linux.json`](docs/verification/linux.json)。
上述 50 项测试是在 Windows 资料复制到本机之前执行的，迁移测试当时使用
真实生成的 TensorFlow 1 检查点与模拟的 Windows 配置路径。
历史权重和报告已在本机 `runs/` 中，且六阶段编排的输入预检已通过。
此后已使用 `1454720` 完成 CPU/GPU 兼容性短续训和性能测量，并在相同场景上测量评测进程数；
这些验证见下文，完整六阶段实验未重新运行，历史模型排名未批量更新。
以下后续章节中的 PowerShell 命令保留作为 Windows 用法参考；Linux 使用
`./.venv/bin/python`、`/` 路径分隔符和上述 `.sh` 入口，Python 参数含义相同。

## GPU 环境与同步并行采样

CPU 环境 `.venv` 与 GPU 环境 `.venv-gpu` 分开安装。后者使用 Python 3.8.20、
NVIDIA TensorFlow `1.15.5+nv22.12` 和 CUDA 11 运行库，保留原有 TensorFlow 1 图与变量命名。
NVIDIA 的构建支持 Ampere 显卡，发布说明见 [NVIDIA TensorFlow Wheel](https://docs.nvidia.com/deeplearning/frameworks/tensorflow-wheel-release-notes/tf-wheel-rel.html)。
模型及 Adam 检查点可跨环境恢复；两套环境的 NumPy/SciPy 版本不同，GPU 浮点运算顺序也可能不同，
兼容不表示随机轨迹或更新结果逐位相同。
2026-12-04 已完成核对：原 CPU 环境及新 GPU 环境各通过 **55 项测试**；
完整测试套件在两套环境中都使用 CPU，另以真实 GPU 完成兼容性续训与吞吐测试。
旧检查点的 **41 个模型/Adam 变量**在 GPU 续训基线中逐项恢复一致，
固定输入下 actor/critic 的 CPU–GPU 最大绝对差分别约为 `9.54e-7` / `1.91e-6`。
GPU 完成 8 步双环境续训后保存的模型，也已由原 CPU 环境读回并核对输出。
原始权重未改写，完整记录见 [`server-performance.json`](docs/verification/server-performance.json)。

### 安装与选择设备

```bash
NVIDIA_TENSORRT_DISABLE_INTERNAL_PIP=1 conda env create --prefix ./.venv-gpu --file environment-linux-gpu.yml
./.venv-gpu/bin/python -m pip install --no-deps -e .
./.venv-gpu/bin/python -m pip check
```

完整依赖锁定在 `requirements-linux-gpu.lock.txt`。GPU 依赖安装在环境内，不替换系统驱动。
两套环境使用同一份仓库代码，包的依赖元数据按 Python 版本选择对应的依赖。

```bash
# CPU，默认单环境采样。
bash scripts/train_mappo_long.sh --dry-run

# 单张 GPU，显式启用 8 个 CPU 环境进程；先查看命令。
bash scripts/train_mappo_gpu.sh --num-envs 8 --dry-run

# 在第二张 GPU 上启动训练；其余超参数与相应 CPU 命令相同。
CUDA_VISIBLE_DEVICES=1 bash scripts/train_mappo_gpu.sh --num-envs 8 --num-timesteps 500000

# 从已有 Windows/CPU 检查点同步续训。
./.venv-gpu/bin/python -m deep_rl_for_swarms.mappo_tools resume \
  runs/20261201_191914_301097_200000steps/1454720 \
  --additional-timesteps 500000 --device gpu --num-envs 8 \
  --learning-rate 5e-5 --learning-rate-schedule cosine --min-learning-rate 1e-5 \
  --test-workers 32 --note "GPU，同步8环境采样，集中更新"
```

Python 入口的新参数 `--device cpu|gpu` 默认为 `cpu`，`--num-envs` 默认为 `1`。
GPU 请求会检查 TensorFlow 的 CUDA 构建及设备可用性，失败时报错。
GPU shell 入口默认使用第一张可见 GPU、允许显存按需增长，并关闭 TF32，使用 float32。
此实现为单个 learner 使用一张 GPU；两张卡可分别运行独立实验，不自动进行双卡梯度同步。
批量评测继续使用 CPU 多进程。

### 与 Windows 版本一致的同步更新语义

每轮采样期间参数固定，所有环境使用主进程同一版 actor/critic。
主进程批量推理动作，环境进程只负责环境步进；所有本轮采样结束后，才执行 PPO/Adam 更新。
采样与参数更新没有重叠，环境进程不计算梯度、不更新参数，也不使用滞后的本地策略副本。

`rollout_steps` 始终表示**本轮所有环境合计的交互步数**，总训练预算也使用这个口径。
例如 `rollout_steps=2048, num_envs=8` 时，每个环境约收集 256 步，然后合并为 2048 步。
每个环境独立计算 GAE，终止处截断、rollout 边界使用该环境的 critic bootstrap；
合并后统一归一化优势，再走与串行模式共用的 PPO、梯度裁剪和 Adam 更新代码。
保持 `minibatch_steps=64, epochs=5` 时，完整 rollout 仍执行 **160 次更新**，每条样本使用 5 次。
最后不足一轮的数据按实际总步数采集，不因环境数而多计或补齐训练步数。

这些约定保持同步 MAPPO 的更新方式。多环境会改变轨迹组成、每条 GAE 片段的长度和随机流，
因此仍需比较训练效果；默认单环境路径保留原来的采样流程。
续训默认继承来源配置中的 `num_envs`，旧配置按 `1` 处理；设备由当前命令指定。
`config.json` 记录环境数量、种子、设备和同步协议，累计步数及旧检查点变量不变。

### 本机训练吞吐实测

以下每项测试两次，每次从同一个 `1454720` 检查点追加 8192 步，排除第一轮 2048 步预热、
监控评测和模型保存，保留真实采样、GAE、PPO 和诊断计算。吞吐使用两次测试的总步数除以总耗时。

| 环境与设备 | 并行环境数 | minibatch_steps | 环境步/秒 |
| --- | ---: | ---: | ---: |
| 原 CPU 环境 | 1 | 64 | 381 |
| NVIDIA 环境，CPU | 8 | 64 | 807 |
| NVIDIA 环境，GPU | 1 | 64 | 311 |
| NVIDIA 环境，GPU | 8 | 64 | **1307** |
| NVIDIA 环境，CPU | 8 | 1024 | 443 |
| NVIDIA 环境，GPU | 8 | 1024 | **1515** |

在同一套 NVIDIA 环境内，8 环境采样下，GPU 在两个 minibatch 配置中分别约为 CPU 的
**1.62 倍、3.42 倍**。单环境直接切换到 GPU 的测试速度低于原 CPU 配置，批量推理与并行采样
对发挥 GPU 作用很重要。因此需要加速时可显式尝试 `--device gpu --num-envs 8`。
这些是短时吞吐结果，个别 CPU 测量有波动；增大 minibatch 或改变环境数的训练效果需另做对照。
默认仍为 CPU、单环境，保留 Windows 串行基线；本次没有启动长期正式训练。

### 本机评测进程数实测

同一个 `1454720` 模型、相同 seed30000 场景，各测试两次，耗时包含进程启动和退出：

| 评测进程数 | 96 场景平均耗时 | 200 场景平均耗时 |
| ---: | ---: | ---: |
| 4 | 37.02 秒 | — |
| 8 | 21.30 秒 | 42.44 秒 |
| 16 | 13.34 秒 | 25.09 秒 |
| 32 | **12.09 秒** | **19.20 秒** |
| 64 | 18.42 秒 | — |

各进程数的逐场景结果完全一致。服务器空闲时，32 个评测进程约为 8 个的 2.2 倍速度；
64 个进程的启动和调度成本更高。因此这台 Linux 服务器默认采用 32 个，
同时运行多个实验时可显式降低，避免多个评测池争用 CPU 和内存。

可重新测试当前机器，输出必须指定新的文件名，历史报告和权重不会被覆盖：

```bash
./.venv/bin/python scripts/benchmark_mappo_evaluation.py \
  runs/20261201_191914_301097_200000steps/1454720 \
  --workers 8 16 32 --episodes 200 --repeats 2 --output logs/eval_benchmark_new.json
```

训练速度测试可使用 `scripts/benchmark_mappo_training.py`，显式指定 `--device`、
`--num-envs`、`--minibatch-steps`、`--output`。它使用真实 rollout 和 PPO 更新，
跳过监控评测和模型保存，并排除第一轮预热；仅用于吞吐测量，不产生可选优的新策略结果。

## 项目结构与用途

本项目用于多智能体连续控制实验，包含智能体聚集（Rendezvous）和追逃（Pursuit-Evasion）环境。当前 TRPO 入口默认运行聚集任务。MAPPO 入口运行追逃任务，集成固定 20 场景监控、周期模型保存和训练后的 200 场景批量筛选。

```text
deep_rl_for_swarms/
  run_multiagent_trpo.py           # TRPO 训练入口，默认 Rendezvous
  run_multiagent_mappo.py          # MAPPO 训练入口，默认 Pursuit-Evasion
  mappo_tools.py                   # 续训、单模型测试和 test-all 批量筛选
  mappo_eval_pool.py               # CPU 多进程场景评测，进程独享环境与策略会话
  mappo_replay.py                  # 可选的近期 rollout 回放、策略变化筛选和批次划分
  mappo_sampling.py                # 可选的同步多进程环境采样，主进程统一推理与更新
  rl_algo/
    trpo_mpi/                     # 支持 MPI 多进程的 TRPO 算法
    mappo.py                      # MAPPO 训练、集中式 critic 和模型筛选
  policies/                       # MLP、mean embedding 等策略网络
  ma_envs/
    base.py                       # 共享的世界状态与运动学实现
    envs/point_envs/              # 聚集、单 prey 追逃和多 prey 追逃环境
    agents/point_agents/          # 智能体观测、动作及 prey 的逃逸策略
  common/                         # 日志、概率分布、模型读写等工具
    mappo_evaluation.py           # 可复用场景、无渲染评测、指标与排名
    mappo_test.py                 # 可选的五场景轨迹导出
    mappo_visualization.py        # MP4 动画及距离曲线导出
test_scenarios/                   # 可复用的验证/演示场景及其初始状态
runs/                             # 每次训练的配置、日志、模型和测试结果
setup.py                          # Python 包与依赖配置
.venv/                            # 本地 Python 运行环境
```

MAPPO 经 `rl_algo/mappo.py` 完成训练和监控，再由 `mappo_tools.test_all_checkpoints` 复评全部保留模型。场景跨模型复用，每次训练的输出保存在 `runs/<时间戳>_<本次新增步数>steps/` 中。

## Installation
```
(optional) virtualenv -p python3 ~/virtual_envs/drl_for_swarms
(optional) source ~/virtual_envs/drl_for_swarms/bin/activate

git clone git@github.com:LCAS/deep_rl_for_swarms.git
cd deep_rl_for_swarms
pip install -e .
```

## Run
single core
```
cd deep_rl_for_swarms
python run_multiagent_trpo.py
```

multi core
```
cd deep_rl_for_swarms
mpirun -np 4 python run_multiagent_trpo.py
```

## MAPPO

From the repository root, use the Linux TensorFlow 1 environment configured above.

```sh
./.venv/bin/python -m deep_rl_for_swarms.run_multiagent_mappo
```

MAPPO trains the continuous-control `PursuitEvasionEnv`, using its example
configuration of 10 pursuers, one scripted evader, `sum_obs_no_ori` observations,
`unicycle` dynamics, a 100-unit periodic world, and communication radius
`200 * sqrt(2)`. Pursuers share the mean-embedding actor. The actor combines
embedded observations of other pursuers with the evader's relative distance
and bearing. A centralized critic receives all pursuer poses and velocities,
the evader position, and episode progress. The actor is updated
with clipped PPO and generalized advantage estimation.

Each rollout is reused for `--epochs` passes: with 2048 environment steps,
64-step minibatches and 5 epochs, each sample is used five times in 160 optimizer
updates. The next rollout replaces the old batch. This is PPO's short-term data
reuse. Old log probabilities and GAE targets stay fixed across the passes over
that rollout. Optional recent-rollout replay is described below; it is disabled
by default.

MAPPO uses a single process and a single-threaded TensorFlow session.
`--num-timesteps` counts environment steps, with all agents acting at each
step. Each update collects up to `--rollout-steps` steps (default 2048).
Each of the `--epochs` passes (default 5) shuffles those steps into minibatches
of up to `--minibatch-steps` steps (default 64), keeping all agents from a
step together.

Training writes cumulative wall-clock time as `ElapsedSeconds` in standard output
and `progress.csv`. Each invocation creates a directory named
`<timestamp>_<num-timesteps>steps` inside `--log-dir` (default `runs/`).
For example, a 16-step run writes to `runs/20261123_173000_123456_16steps/`.
Every `--eval-interval` training steps (default 50,000), MAPPO evaluates the
updated policy in a separate environment. Evaluation runs at the first update
boundary at or after each interval, and always at the final training step.
With 2048-step rollouts, the first evaluation runs at step 51,200.
Each evaluation runs `--eval-episodes` complete episodes (default 20), using
deterministic policy mean actions. The fixed episode seeds start at
`--eval-seed` (default 10,000), so each evaluation uses the same 20 initial
scenarios. Evaluation preserves the training NumPy random state and its steps
are excluded from the training budget. Elapsed time includes evaluation.

The selection score is the mean episode return, computed by summing the mean
agent reward over each full episode. Higher scores select a new best model.
`EvalMeanReturn`, `EvalStdReturn`, `EvalSuccessRate`, `EvalMeanMinimumDistance`
and `EvalMeanFinalDistance` are logged on evaluation rows in `progress.csv`,
with `nan` on other rows. `BestEvalReturn` tracks the best monitor return.
These scores measure performance on the fixed evaluation scenarios.

Every `--checkpoint-interval` new environment steps (default 50,000), keep a
checkpoint at the next update boundary. Always save the final step, including
a partial last interval; a coincident periodic/final checkpoint is saved once.
Monitor improvements and resumed baselines are also retained. Old models are
never deleted. Saving and monitoring have independent intervals.
Each model has its own `<cumulative-training-step>/` directory with the `model`
prefix. `checkpoints.json` lists all new saves in `checkpoints`; `best` remains
the highest 20-scenario monitor return, `final` is the last step, and `selected`
points to the leader of the latest completed post-training validation ranking.

A TensorFlow 1 checkpoint consists of `.data-00000-of-00001` (variable values),
`.index` (variable index), and `.meta` (graph) files sharing the same prefix.
The `checkpoint` text file tracks the latest saved prefix. Pass the prefix
returned by `tf.train.latest_checkpoint(step_dir)` to `Saver.restore`.

### Post-training validation and optional animation

By default, training invokes `test-all`: evaluate every physically saved model
on the same 200 scenarios, each for at most 1024 steps, using policy mean actions.
`--test-interval N` independently limits the checkpoints evaluated **after training**:
select the first saved model at or after each N-new-step boundary, plus the earliest
and latest saved models. Zero (the default) evaluates all saved models. The interval
does not launch large validation batches during training or change checkpoint saving.
Use `--no-test` to skip this step without changing monitoring or checkpoint saving.
Default validation seeds 30,000–30,199 are separate from monitor seeds
10,000–10,019 and the legacy five demonstration seeds 20,000–20,004.
Use `--test-episodes`, `--test-seed`, or `--test-scenarios` to choose another
shared suite. A validation seed range overlapping monitoring is rejected.

Post-training validation uses up to eight CPU processes by default (capped by
logical CPU count). `--test-workers N` controls this for training and `resume`;
standalone `test` and `test-all` use `--workers N`. Set N to 1 for serial execution.
The pool splits each model's scenarios into small chunks, so both single-model
and multi-model validation can use all workers. Each process owns an independent
environment and single-threaded TensorFlow CPU session; GPU memory is not used.
Original scenario order is restored before computing aggregate metrics, keeping
the same seeds, capture rules and ranking as serial evaluation. Fixed 20-scenario
monitoring during training still runs serially. Small suites may take longer in
parallel because Windows must start fresh Python/TensorFlow processes.

The scenario seeds, initial pursuer positions and headings, and evader positions
are saved before training to `test_scenarios/pursuit_<settings-hash>_seed30000_200episodes.json`.
Future runs with the same settings reuse those states. Use `--test-scenarios`
to choose another JSON path and `--test-seed` to choose a different fixed set.
The tested scenarios are also copied into the run's test results.

Default validation exports only a ranked CSV plus metadata/scenario JSON files,
without per-scenario directories, plots, trajectories or video. This is a
checkpoint-selection validation suite, not a final untouched test set.
Optional five-scenario MP4 export requires `test --artifacts`, system FFmpeg
or the optional `imageio-ffmpeg` package.
The latter includes the FFmpeg executable. Install it in the training environment:

```sh
python -m pip install imageio-ffmpeg==0.4.9
```

All artifacts are inside the timestamped training directory:

```text
<timestamp>_<num-timesteps>steps/
  config.json
  progress.csv
  checkpoints.json
  <each-retained-step>/model.data-00000-of-00001, model.index, model.meta, checkpoint
  test/validation_200_seed30000/
    scenarios.json
    metadata.json
    summary.csv
```

`summary.csv` has one row per model, sorted by **success rate descending,
mean minimum distance ascending, mean final distance ascending**. Exact ties
share a rank, with stable step/path ordering for display. Distances use torus
geometry. Capture means distance strictly less than 1 after an environment step;
capture at step 1024 counts as success. Both distance means include successes
and failures. Minimum distance includes the initial state; final distance is
measured at capture or timeout. It is not the time-average distance.
`mean_minimum_distance_failure` averages the same per-scenario minimum only over
uncaptured scenarios. It is diagnostic and does not participate in ranking.
With no failures, its value is blank. A historical row not yet re-evaluated can
also be blank; enrichment metadata identifies which historical rows were updated.
Minimum distance includes reset state, while capture is checked after a step:
an initially overlapping evader that escapes before step 1 can therefore have a
minimum below the capture radius despite being classified as a failure.

Columns include `rank`, `step`, `aliases`, `episodes`, `success_count`,
`success_rate`, `mean_minimum_distance`, `mean_final_distance`,
`mean_minimum_distance_failure` (only uncaptured scenarios; blank if none),
`success_rate_ci95_low/high` (Wilson), `mean_episode_return`, `std_episode_return`,
`mean_episode_steps`, `mean_capture_steps_success` (blank if no captures),
and `elapsed_seconds`. Only the three stated metrics participate in ranking.
Checkpoint paths are retained in `metadata.json` and omitted from the CSV;
`step` identifies the model directory within the run.
The interval describes scenario uncertainty for a fixed policy, not variation
across independently trained policies. CSV is updated after each model;
`metadata.json` marks the batch as running, complete, failed, or interrupted.
It also records the worker count and total `batch_wall_seconds`. Under parallel
evaluation, each model's `elapsed_seconds` measures first chunk start to last
chunk completion, excluding initial process startup/queue wait. These model times
can overlap; sum them only for serial evaluation. Reused rows retain their old times.

`aliases` joins all matching model labels with semicolons, for example
`best;selected` or `final`; unlabeled periodic models have an empty value.
The labels are an export snapshot, also recorded in `metadata.json` as
`alias_snapshot`. Batch validation assigns `selected` to its own completed
ranking's leader. A single-model test displays existing labels without selecting
a new winner. Later validations update the run's alias but do not rewrite old CSVs.

For a short smoke run:

```sh
.\.venv\python.exe -m deep_rl_for_swarms.run_multiagent_mappo --num-timesteps 16 --rollout-steps 8 --minibatch-steps 4 --epochs 1 --eval-interval 8 --eval-episodes 1 --no-test --log-dir runs
```

### 续训与独立测试

辅助入口统一放在 `deep_rl_for_swarms/mappo_tools.py`，提供 `resume`、`test`、`test-all`。
在仓库根目录运行：

```powershell
# 从 40 万步模型追加 60 万环境步，最终累计 100 万步
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools resume runs\20261123_105105_337779_400000steps\400000 --additional-timesteps 600000 --note "从40万步模型继续训练60万步"

# 单独测试 40 万步模型
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools test runs\20261123_105105_337779_400000steps\400000

# 一键复评某个 run 保留的全部模型，默认 200 场景
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools test-all runs\20261123_122746_387474_600000steps

# 指定 8 个评测进程；单模型 test 也支持 --workers
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools test-all runs\20261125_090408_702662_499648steps --workers 8

# 中断旧串行评测后，复用已完成的模型，剩余模型并行评测到新目录
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools test-all runs\20261125_090408_702662_499648steps --workers 8 --reuse-report runs\20261125_090408_702662_499648steps\test\validation_200_seed30000 --output-dir runs\20261125_090408_702662_499648steps\test\validation_200_seed30000_parallel

# 也可以传运行目录，用 best/final/selected 选择模型；默认 final
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools test runs\20261123_105105_337779_400000steps --model best

# 原来的五场景动画改为显式启用(200场景目前就不生成场景动画了, 后续可以加上一个, 指定场景生成动画的)
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools test runs\20261123_105105_337779_400000steps\400000 --artifacts
```

`resume` 默认继承来源 `config.json` 的环境、训练参数和种子，
恢复 actor、集中式 critic 和 Adam 的动量等状态，所有原有可训练参数继续更新。
如需改变超参数，可以显式传入 `--learning-rate`、`--entropy-coef`、`--gamma`、
`--lam`、`--clip`、`--epochs` 等；使用 `--no-test` 可跳过续训后的自动批量评测。
`--capture-bonus 1` 在真实捕获时额外给团队共享的 +1 奖励；`--capture-bonus 0`
恢复原距离奖励。新训练默认 0，续训默认继承来源配置的奖金，旧配置缺少该字段时按 0 处理。
捕获终止直接使用 `nearest_distance < capture_radius`，与奖励数值无关；超时失败不发奖金。
原距离奖励公式在环境代码注释中保留，非捕获时奖励公式不变。

```powershell
# 从当前 901760 模型追加 50 万步，捕获奖金 +1，熵系数保持 0.001
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools resume runs\20261125_090408_702662_499648steps\901760 --additional-timesteps 500000 --entropy-coef 0.001 --capture-bonus 1 --test-workers 8 --note "从901760续训50万步，捕获奖金+1，entropy_coef=0.001"
```

这条命令累计训练至 1401760 步，在新的 run 中保存模型。`config.json` 的 `reward`
记录奖励模式、版本及奖金，`continuation.reward_overrides` 和历史链记录奖励参数变化。
奖励配置与场景初始状态分开保存，因此继续复用原 20/200 场景及其种子。
训练监控、训练后自动筛选、独立评测和动画导出都使用对应 run 保存的奖励配置。
新旧奖励下的回报数值不能直接比较；捕获率和距离指标的定义保持一致。
复用报告时会核对奖励配置，避免混用不同奖励下的回报。

### 余弦学习率和更大的捕获奖金

新训练和 `resume` 都支持：

```text
--learning-rate-schedule cosine --learning-rate 0.0003 --min-learning-rate 0.00001
```

学习率采用 `min_lr + 0.5 * (initial_lr - min_lr) * (1 + cos(pi * p))`。
其中 `K=ceil(本次新增步数/rollout_steps)`，第 `k` 个 rollout 更新使用
`p=k/(K-1)`；首个更新用初始学习率，最后一个更新用下限。同一 rollout 的所有
epoch/minibatch 使用同一学习率。若整个预算只有一次更新，则使用初始学习率。
不会周期性重启，actor 和 critic 共用当前学习率。

默认仍为 `constant`，旧配置没有调度字段时也按恒定学习率处理。续训默认继承
来源的调度模式和参数，但会按本次新增预算从配置中的初始学习率重新开始调度；
不会接着旧 run 的余弦进度走。如需从更低学习率开始，显式设置 `--learning-rate`。
`config.json.training` 保存参数，`learning_rate_schedule_runtime` 说明进度口径，
`continuation.training_overrides` 记录覆盖。`progress.csv` 新增 `LearningRate`，
记录该次更新中 Adam 实际使用的学习率。模型权重及 Adam 状态保持可恢复，学习率
用标量输入控制，不向检查点增加新变量。

捕获奖金已支持任意有限非负数，包括 `--capture-bonus 100`。例如下列参数组合
可用于后续选择检查点、训练预算后的 `resume` 命令：

```text
--learning-rate-schedule cosine --learning-rate 0.0003 --min-learning-rate 0.00001 --capture-bonus 100
```

`100 * 0.99^450` 约为 1.086，但这是从 450 步之前看该奖金的贡献；在捕获附近，
奖励和 critic 的终止目标仍接近 100。当前 critic 的 MSE 没有价值归一化，不能仅凭
折扣后的数值认定 100 合适。建议将“余弦 + 奖金 1”和“余弦 + 奖金 100”作为
同起点、同种子的对照。旧配置、已保存模型以及正在执行的评测不会被改成奖金 100。

### 熵系数余弦下降与 minibatch 对照

新训练和续训支持独立于学习率的熵系数调度，默认 `constant` 保持旧命令的行为。
例如让熵系数从 `0.01` 逐步下降到 `0.001`：

```text
--entropy-coef 0.01 --entropy-coef-schedule cosine --min-entropy-coef 0.001
```

每轮 rollout 更新前计算 `c = c_min + 0.5 * (c_start - c_min) * (1 + cos(pi * p))`，
其中 `p = update_index / (planned_updates - 1)`。第一轮使用初值、最后一轮使用下限，
一轮内所有 epoch/minibatch 使用相同系数；只有一轮更新时使用初值。
系数必须有限且满足 `0 <= min_entropy_coef <= entropy_coef`。
续训继承来源参数；旧配置补为 `constant`、下限 `0`，新的余弦阶段按本次追加预算重新开始。
actor、critic 和 Adam 恢复，策略方差不会按熵系数调度重置。

调度改变损失中的 `-c * H` 权重，鼓励前期维持更多探索；它不会直接设定动作标准差，
也不保证熵随时间单调下降或保证避免方差收缩。`progress.csv` 新增 `EntropyCoef`，
与测量得到的 `Entropy` 区分；`ActionStd1`、`ActionStd2` 是更新结束后的动作标准差，
`OptimizerUpdates` 是本轮实际 Adam 更新次数。配置的 `entropy_coef_schedule_runtime`
记录进度和续训口径。调度使用 placeholder，不增加 TensorFlow 检查点变量。

关闭回放、`rollout_steps=2048`、`epochs=5` 时：

| `minibatch_steps` | 每个 epoch 的梯度更新次数 | 每个 rollout 的梯度更新次数 | 每个样本使用次数 |
| --- | --- | --- | --- |
| 64 | 32 | 160 | 5 |
| 1024 | 2 | 10 | 5 |

这里 minibatch 的单位是环境步，保留每一步的全部 10 个追捕者：64 步包含 640 条 actor
局部样本和 64 条 critic 全局样本，1024 步包含 10240 条 actor 样本和 1024 条 critic 样本。
每个 epoch 打乱并完整遍历一次 rollout。减少更新次数与降低学习率并不等价，较大批次也不
保证效果更好。做批次对照时，两组使用相同训练预算、种子、奖励、学习率和熵系数调度。

脚本增加 `-MinibatchSteps`、`-EntropyCoefSchedule` 和 `-MinEntropyCoef`，原有默认值保留。
例如先做 200 万步实验，使用两个 minibatch 和熵系数衰减：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\train_mappo_long.ps1 -NumTimesteps 2000000 -MinibatchSteps 1024 -EntropyCoef 0.01 -EntropyCoefSchedule cosine -MinEntropyCoef 0.001
```

对照组只把 `-MinibatchSteps 1024` 改为 `-MinibatchSteps 64`。
改变训练总预算也会改变学习率和熵系数的衰减速度，比较时应保持预算一致。

### 从头训练 1024 万步

新训练入口现在支持 `--entropy-coef`，默认保持 `0.01`；本次长训练脚本显式设为
`0.001`，捕获奖金设为 `1`。它创建全新的 actor、critic 和 Adam，不恢复旧模型。
在项目根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\train_mappo_long.ps1
```

脚本使用 10240000 环境步、种子 1、`2048/64/5` 的 rollout/minibatch/epochs、
`3e-4 → 1e-5` 的全程余弦学习率，关闭历史回放。固定 20 场景每 10 万步监控，
每 5 万步保留模型，训练后按 20 万步间隔选择候选，用同一组 200 场景、8 个进程复评。
配置和结果进入新 `runs/` 目录；终端日志同时保存到 `logs/mappo_long_<时间戳>.log`。

三个间隔都可以单独指定，单位是环境交互步，不是“万步”：

| 脚本参数 | Python 命令参数 | 含义 |
| --- | --- | --- |
| `-EvalInterval 100000` | `--eval-interval 100000` | 训练中固定小验证集的监控间隔 |
| `-CheckpointInterval 50000` | `--checkpoint-interval 50000` | 保留模型间隔 |
| `-TestInterval 200000` | `--test-interval 200000` | 训练后候选模型的步数间隔 |

例如更换种子、调整复评间隔，或只查看命令而不训练：

```powershell
.\scripts\train_mappo_long.ps1 -Seed 2 -TestInterval 500000
.\scripts\train_mappo_long.ps1 -DryRun
```

`-TestInterval 0` 复评全部保存模型，`-NoTest` 跳过训练后的大规模复评。
`-NumTimesteps`、`-LearningRate`、`-MinLearningRate`、`-EntropyCoef`、
`-CaptureBonus` 和 `-TestWorkers` 也可以显式覆盖。

`progress.csv` 同时记录只读更新诊断：`ApproxKL` 是全部 PPO epoch 后在当前新采集
rollout 上按 agent 平均的 k3 估计，`ClipFraction` 是其概率比超出裁剪区间的比例；
`ExplainedVarianceBefore` / `ExplainedVariance` 分别比较更新前后 critic 对同一组冻结
GAE return targets 的拟合，目标方差为 0 时记为 NaN。这些诊断也适用于恢复旧检查点，
不新增模型参数、不改变损失或采样随机流；未包含 KL 提前停止或价值归一化。

### 顺序执行 A/C/D 对照、1000 场景复评和 200 万步新训练

在项目根目录执行统一脚本：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_mappo_experiments.ps1
```

默认使用 8 个评测进程，依次完成以下六个任务，前一个成功后才启动后一个：

| 任务 | 起点 | 新增环境步数 | minibatch | 余弦学习率 | 熵系数 |
| --- | --- | --- | --- | --- | --- |
| A | `20261201_191914_301097_200000steps/1454720` | 500000 | 64 | `5e-5 → 1e-5` | 固定 0.001 |
| C | 同 A | 500000 | 64 | `1e-5 → 2e-6` | 固定 0.001 |
| D | 同 A | 500000 | 1024 | `1e-5 → 2e-6` | 固定 0.001 |
| test_1804928 | `20261202_195030_975141_500000steps/1804928` | 1000 场景复评 | — | — | — |
| test_1954720 | `20261202_195030_975141_500000steps/1954720` | 1000 场景复评 | — | — | — |
| fresh_2m | 从头初始化 | 2000000 | 1024 | `3e-4 → 1e-5` | 余弦 `0.01 → 0.001` |

A/C/D 完整恢复同一起点的 actor、critic、Adam，统一种子 1、rollout 2048、epochs 5、
奖金 1、关闭回放。每 5 万步监控/保存，训练后复评所有保留模型，使用固定 seed30000 的
200 场景。B 使用已有的 `20261202_195030_975141_500000steps`，不会重新训练。
fresh_2m 调用现有 `train_mappo_long.ps1`，每 10 万步监控、每 5 万步保存，训练后按
20 万步间隔复评候选，其他参数对应前文的 200 万步熵衰减实验。

两次 1000 场景测试都显式使用已存在的 seed40000 场景 JSON，与 `1454720` 的历史
1000 场景报告比较，读取实际基线数值（当前为 60.9%），不把该数值写死。
若已有完整且协议一致的测试报告，会复用；新结果写入本次套件自己的报告目录，
不会覆盖历史报告。

本次所有新训练和汇总进入 `runs/experiment_suites/<时间戳>/`：

- `A/`、`C/`、`D/`、`fresh_2m/` 下分别保存各自的时间戳 run。
- `reports/factorial_final_200_seed30000.csv` 对齐 A/B/C/D 的 50 万步终点，均为累计 `1954720`。
- `reports/comparison_1000_seed40000.csv` 比较基线和两个新测模型，并给出相对基线的成功率差。
- `state.json` 保存各阶段状态、实际 run/报告位置和命令；终端会打印本次套件路径。

阶段日志写入 `logs/mappo_experiments_<时间戳>/`。脚本遇到失败会停止，已完成任务不重跑。
原进程退出后，可使用同一个套件路径接着执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_mappo_experiments.ps1 -Resume runs\experiment_suites\<时间戳>
```

若训练已经写出最终检查点、只是训练后复评失败，会补评测并复用已完成的模型结果。
若训练中途失败，重试该组会从原定共同起点重新开始，旧的不完整 run 保留；不会把
中断采样器当成可精确恢复的状态。训练完成的判据是有效的最终检查点与完整复评报告。
可用 `-Workers 4` 调整评测进程数；恢复时不指定则继承此前配置。

先检查六条命令、输入文件和输出规划而不训练：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_mappo_experiments.ps1 -DryRun
```

独立复评间隔同样适用于 `resume --test-interval N`，默认继承来源配置的
`test.checkpoint_interval`；旧配置缺少该字段时仍复评全部模型。
单独调用 `test-all` 默认仍评测全部保存模型，显式传入该参数才会筛选：

```powershell
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools test-all runs\<run目录> --test-interval 200000 --workers 8
```

筛选阈值以本次 run 的起点为基准：从头训练为 0，续训为来源模型步数。阈值落在
两个检查点之间时选择后一个，始终保留最早和最后一个可用检查点；不额外保存未训练的
0 步模型。其他模型文件保留，可另用 `test` 或 `test-all --test-interval 0` 评测。
例如保留了 51200、100352、151552、200704、251904 步的模型，间隔 20 万时选择
51200、200704 和最终 251904。监控 best 不会自动绕过此筛选规则。
候选范围记录在报告 `metadata.json.candidate_selection`，包含可用、采用和跳过的步数；
`selected` 仅代表本次候选范围内的最优模型。已有报告仍受保护，改变范围重评时使用
`--output-dir` 指定新目录，或通过 `--reuse-report` 将相同场景的完整结果复用到新报告。

### 实验性近期 rollout 回放

新训练和 `resume` 可显式启用回放；默认 `--replay-mode none` 继续使用原 MAPPO。
实现参考 [AMBER 论文](https://arxiv.org/abs/1710.04423) 的近期批次回放、批次筛选
和固定优化次数设计，针对本项目的共享 actor / 集中式 critic 做了改造。
它不是论文的完整复现，也不提供完全的 off-policy 校正或性能提升保证。

```text
--replay-mode amber --replay-max-batches 2 --replay-max-divergence 0.1
```

容量 2 **包括当前 rollout**，即至多复用前一批 2048 步，不是 2 个 episode。
每批保存观测、全局状态、原始采样动作、采样策略的 log probability，以及当时的
原始 GAE 和 critic 回归目标。历史 log probability 和目标不会被当前网络覆盖。
每轮更新前，在历史数据上重新计算当前策略 log probability，按如下指标筛选整批：

```text
mean_time(abs(exp(sum_agents(current_logp - behavior_logp)) - 1)) <= 0.1
```

这里检查所有追捕者的联合动作概率比；每个 agent 的 log probability 已包含动作
各维度。超过阈值或出现非有限值的历史批次不参与本轮更新，当前批次始终保留。
策略优化仍采用原 MAPPO 的逐 agent PPO 比率；联合概率只用于历史批次筛选。
这类近期筛选不能消除历史状态分布和 GAE 的偏差，应当通过对照实验决定是否采用。
阈值固定为配置值，没有复现论文中的阈值退火；PPO clip 等原有参数不自动改变。

正常 2048 步 rollout、64 步 minibatch、5 epochs 时：一批有效数据使用 64 步
minibatch，两批有效数据使用 128 步 minibatch，均为每轮 160 次 Adam 更新。
有效数据在每个 epoch 内打乱并完整遍历一次；短的最后一个 rollout 也保持其
原有更新次数，用大小接近的 minibatch 覆盖有效池。全部 agent 按环境步一同采样。
优势在有效数据池上统一归一化，critic 目标仍为采集时冻结的未归一化目标。
回放会增加计算量，固定的是更新次数，并不是计算时间。

以下是 `progress.csv` 的回放诊断列；其中 `OptimizerUpdates` 在所有训练模式下记录，
以 `Replay` 开头的列仅在启用回放时记录：

| 列 | 含义 |
| --- | --- |
| `ReplayBufferBatches` | 内存中保留的 rollout 批数，含当前批 |
| `ReplayActiveBatches` / `ReplayRejectedBatches` | 本轮采用/拒绝的批数 |
| `ReplayTrainingSteps` | 本轮训练池的环境步数，含历史数据 |
| `ReplayHistoricalSteps` | 本轮实际复用的历史环境步数 |
| `ReplayMaxJointRatioDeviation` | 历史批次中最大的联合概率比偏差，含被拒绝批次 |
| `ReplayMaxActiveJointRatioDeviation` | 被采用批次中最大的偏差 |
| `OptimizerUpdates` | 本轮实际 Adam 更新次数 |

如果 `ReplayHistoricalSteps` 长期为 0，则回放没有实际生效；先检查策略变化，
不要只根据“开了 buffer”解释结果。额外回放步数不会计入训练环境交互步数。
配置和 `continuation.training_overrides` 记录回放参数，`replay_runtime` 记录算法口径。
续训默认继承来源配置，`--replay-mode none` 可关闭。

旧模型可直接作为起点，actor、critic、Adam 均恢复。缓冲区只存在于本次进程内，
不会写入检查点，续训从空缓冲区开始；已有模型和历史日志没有可供恢复的 rollout。
这也确保不混用旧奖励函数下采集的数据。监控和训练后验证数据从不进入缓冲区。

建议先在同一起点、种子、奖金和学习率方案下，只比较 `none` 与 `amber`，
追加相同的 10 万步；奖金 1 与 100 的比较可另做一组，不要把效果混在一起解释。
例如以下 PowerShell 命令运行两组，其他参数保持一致，训练后默认复评所有检查点：

```powershell
$ckpt = "runs\20261125_175110_073807_500000steps\1202816"
$common = @("--additional-timesteps", "100000", "--seed", "1", "--entropy-coef", "0.001",
            "--capture-bonus", "1", "--learning-rate-schedule", "cosine",
            "--learning-rate", "0.0003", "--min-learning-rate", "0.00001", "--test-workers", "8")
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools resume $ckpt @common --replay-mode none --note "余弦学习率，奖金1，无回放对照"
.\.venv\python.exe -m deep_rl_for_swarms.mappo_tools resume $ckpt @common --replay-mode amber --replay-max-batches 2 --replay-max-divergence 0.1 --note "余弦学习率，奖金1，近期回放实验"
```

### 续训配置与测试输出

旧配置缺少 `checkpoint_interval` 时补为 50000；旧五场景测试配置升级为
200 场景/种子 30000。新协议的场景数和种子继续继承，可显式覆盖。
`--help` 列出全部可覆盖选项。当前工具要求模型结构和环境运行参数与现有实现兼容。

续训创建独立的 `<时间戳>_<追加步数>steps/`，默认放在来源 run 的同级目录，
可用 `--log-dir` 指定新的父目录。旧训练日志和模型不被覆盖。
新配置中的 `num_timesteps` 表示本次追加步数；`continuation` 记录来源 run/config/模型、
来源累计步数、追加步数、目标累计步数、备注、参数覆盖及多次续训的 `history`。
例如从 400000 步追加 600000 步，`source_step=400000`、`additional_timesteps=600000`、
`target_total_timesteps=1000000`。日志 `TimestepsSoFar` 和模型文件夹使用累计步数，
`TimestepsThisRun` 使用本次新增步数。评估间隔按本次新增步数计数。

续训会重新评估起点模型，在新 run 中保留本地基线。后续刷新 best 时基线也不删除。
不复制其他未选中的来源模型。环境、NumPy 和 TensorFlow 随机流重新开始；
旧检查点未保存采样器与回合状态，因此这不是逐位复现原训练轨迹的断点恢复。

独立 `test` 支持步数文件夹、`model` 前缀、`.index`/`.meta` 文件或 run 文件夹，
默认输出为来源 run 的 `test/<模型累计步数>/validation_200_seed30000/`，
内容与批量评测相同，只有一个模型行；批量输出为 `test/validation_200_seed30000/`。
这两个新路径可与已有五场景结果共存。已有报告会报错保护；可先移动旧目录，
或用 `--output-dir` 指定新目录。`test-all` 也支持该选项。
`--test-episodes`、`--test-scenarios`、`--test-seed` 控制验证集。
`--workers` 控制独立评测的进程数；新训练和续训用 `--test-workers`，默认最多 8 个。
续训使用当前机器的默认评测进程数，可显式覆盖；不会继承旧配置中保存的进程数。
修改代码不会让正在运行的串行评测切换到并行。需要切换时，可先在旧终端按
Ctrl+C，然后用 `--reuse-report <旧报告目录>`、`--output-dir <新报告目录>` 继续。
程序逐项核对场景初始状态和评测规则，复用旧 `metadata.json` 中完整评测完且指标齐全的模型；
当前只完成一部分场景的模型仍需重新评测。旧 CSV/JSON 保留，所有模型完成后才
更新 `selected`。旧版串行报告也可复用；缺少失败场景平均最小距离的模型会重新评测，
因为该指标无法从已有总体均值准确推算。复用要求检查点权重仍是当时的原文件。
本机 8 核 16 线程的短测支持使用 8 个进程；同时运行多个批次时要合计进程数。
`--artifacts` 则保留原来的五场景 `test/<step>/` 目录格式，才使用动画参数。
批量完成后 `checkpoints.json` 增加 `selected` 别名；旧 `best`/`final` 含义不变。
旧运行被移动后，工具会尝试使用运行目录内已复制的测试场景。
Windows 下辅助命令会临时补充旧 SciPy wheel 的 DLL 搜索目录，不修改依赖安装。

检查续训恢复、Adam 状态、累计步数、配置继承和历史链：

```powershell
.\.venv\python.exe -m unittest discover -s tests -p "test_mappo*.py"
```

## Linux GPU 更新方式 2×2 对照

入口为 `scripts/run_mappo_update_ablation.sh`。默认从 Windows 历史 +10 候选
`runs/capture_bonus_experiments/bonus_10/20261203_165021_661933_500000steps/1954720`
恢复相同的 actor、critic 和 Adam。四组与三个续训随机种子共 12 个 run，顺序执行：

| 组别 | 梯度裁剪 | 价值归一化 |
|---|---|---|
| A | actor/critic 共同裁剪 | 无 |
| B | actor/critic 分别裁剪 | 无 |
| C | 分别裁剪 | PopArt 输出保持归一化 |
| D | 共同裁剪 | PopArt 输出保持归一化 |

统一使用 `.venv-gpu`、一张 GPU、8 个同步 CPU 环境，各追加 500000 环境步，
终点为各自 run 的 `2454720`。种子为 1、2、3，属于同一已训练检查点的续训重复，
不是三个从头初始化的独立训练。保持 rollout/minibatch/epochs=`2048/64/5`、
gamma/lambda=`0.99/0.98`、PPO clip=`0.2`、奖金 10、熵系数固定 0.001、关闭 replay。
2048 是所有环境的合计，完整 rollout 每环境采集 256 步。学习率在每次续训的
50 万步预算内重新按余弦从 `5e-5` 下降到 `1e-5`，四组调度一致。

```bash
# 仅打印 12 条命令，不创建正式 run。
bash scripts/run_mappo_update_ablation.sh --dry-run

# 正式执行；学习器统一使用 GPU 0，场景评测使用最多 32 个 CPU 进程。
CUDA_VISIBLE_DEVICES=0 bash scripts/run_mappo_update_ablation.sh

# 已完成的训练和评测可复用；必须使用同一 Python、可见 GPU、源权重和训练代码。
CUDA_VISIBLE_DEVICES=0 bash scripts/run_mappo_update_ablation.sh \
  --resume runs/update_ablation/<套件时间戳>
```

运行前检查 GPU 可用性，失败时不自动切换到 CPU。若确实要做 CPU 实验，整套统一使用
`bash scripts/run_mappo_update_ablation.sh --device cpu`，仍使用同一 `.venv-gpu` 依赖环境。
`--groups A B`、`--seeds 1` 可在新套件中缩小范围；`--steps` 可修改统一追加预算。
恢复套件时以 `state.json` 中记录的配置为准，不接受临时更换因素。

每 5 万步保留检查点并用固定 20 场景监控。每个 run 训练完成后，全部已保存模型在
seed `30000–30199` 的 200 场景上筛选 `selected`；固定终点 `final` 和该 `selected`
都在相同 seed `40000–40999` 的 1000 场景上评测，并保存逐场景成败。两别名指向同一
检查点时只评测一次，`model_roles.json` 记录两者引用的结果。套件也复评共同起点。
`selected` 的选择仍只依据 200 场景，1000 场景用于最终比较，不反向重选别名。
200/1000 场景都用于验证与比较，不充当未见过的最终测试集。

输出位于 `runs/update_ablation/<时间戳>/`：

- `state.json`：输入、代码/源模型指纹和各阶段状态。
- `reports/final_1000.csv`：12 个固定终点模型的指标。
- `reports/selected_1000.csv`：各 run 的 selected 在 1000 场景上的主比较表，含检查点步数。
- `reports/model_comparison_1000.csv`：final/selected 两种角色的合并表，含步数与权重路径。
- `reports/group_summary_1000.csv`、`reports/group_summary_selected_1000.csv`：分别汇总 final、selected 的跨续训种子均值、样本标准差及范围。
- `reports/paired_1000.csv`、`reports/paired_selected_1000.csv`：分别给出 final、selected 的逐种子 B−A、D−A、C−B、C−D、C−A 配对成败变化。
- `reports/<组别_seed>/scenarios.csv`：1000 场景的逐场景记录。
- `reports/<组别_seed>/selected_1000/`：selected 与 final 不同时的 1000 场景结果。
- `reports/<组别_seed>/model_roles.json`：final/selected 的步数、路径、指标及是否共用结果。
- 每个 run 的 `test/validation_200_seed30000/`：检查点筛选及 `selected` 别名。

只补齐已完成训练的 final/selected 评测，不启动训练，可执行：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_mappo_update_ablation.sh \
  --resume runs/update_ablation/<套件时间戳> --backfill-completed --evaluation-workers 8
```

该模式只使用 CPU 评测，跳过未完成组，保留原套件的中断状态。已有 final 结果直接复用。
`--evaluation-workers` 只修改评测进程数，可在恢复时覆盖，不改变任何训练设置。
恢复仍严格检查代码和源模型指纹；旧套件的评测脚本更新必须先验证训练文件和训练命令
未变化，再备份、迁移指纹，不能直接清除检查来接受不明代码变化。本机
`20261208_090600_751456` 套件已按此方式迁移，原模型和训练配置保留。

训练子进程日志位于 `logs/update_ablation_<套件时间戳>_<组别_seed>.log`。
中断后的完整训练可直接复用，未完成的评测可补齐。若训练中途被打断，当前采样器
没有随机流断点恢复；入口会停止并要求先保留、移走该未完成 run，再从共同起点重跑此组，
避免静默增加预算或把不同训练过程混为同一个 run。

单独续训也支持 `--gradient-clipping joint|separate` 和
`--value-normalization none|popart`；默认继承配置，旧 run 默认为 `joint/none`。
四组均使用一个 Adam、相同学习率与 0.5 的裁剪上限；B 仅改变梯度裁剪分组。
归一化每轮只读取新 rollout 的原始 GAE targets，累计运行均值/方差，在整轮 PPO 内冻结；
归一化前后的 raw V 通过仿射转换 critic 输出层保持一致，计算 GAE 时使用还原后的 raw V。
critic 的 Adam 一阶/二阶矩随坐标变化转换；actor 和其 Adam 状态不做此转换。
统计量和优化器状态随检查点保存，后续续训继续恢复，标准差下限为 0.01。
不能直接对归一化检查点关闭归一化，入口会报错，防止把归一化输出当成原始价值。

新增日志包括 actor/critic 裁剪前后梯度范数、实际参数变化、价值目标运行统计与
`RawValueMSE`。梯度范数是各次 minibatch 更新的均值，critic 包含 loss 系数 0.5；
参数变化覆盖整轮优化器更新，不包含 PopArt 坐标转换。C/D 的 `ValueLoss` 使用归一化尺度，
不能与 A/B 的该值直接横向比较；使用 raw 尺度的 `RawValueMSE`、ExplainedVariance、KL
及捕获率共同判断。原来的 A 更新路径保留，已用短训练验证所有模型和 Adam 变量逐项一致。
