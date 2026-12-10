# 项目约定

- 诊断、测试和临时脚本生成的 `.log` 文件统一放在 `logs/` 下，不要放在项目根目录。
- `runs/` 下时间戳范围为 `20261123` 至 `20261202` 的目录，以及 `runs/capture_bonus_experiments/`、`runs/experiment_suites/`，均为已复制到本机的 Windows 历史训练和测试记录；奖金实验内部也包含 `20261203` 的 run。
- `runs/linux_smoke/` 是 Linux 适配时生成的短训练与评测验证记录。区分历史实验的运行平台与当前文件保存位置，复制到 Linux 不代表已在 Linux 上重测。
- 2026-12-10 当前工作副本从 `3090:/home/hdy/deep_rl_for_swarms_adaptation` 迁入 `/home/lzc/deep_rl_for_swarms_adaptation`，本机 GPU 为 RTX 4090 D。README 中 2026-12-03/04 的 Linux 性能与验证记录来自 3090，不能当作本机性能。
- `runs/update_ablation/20261208_090600_751456/` 是 3090 的 Linux 历史实验；`runs/update_ablation_migrated/20261208_090600_751456/` 是为本机续跑修正路径的副本，已有 A/B/C 结果仍来自 3090。`runs/linux_smoke/local_4090d_20261210/` 才是本机本次新执行的短验证。
