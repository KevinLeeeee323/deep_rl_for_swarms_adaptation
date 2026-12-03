# 项目约定

- 诊断、测试和临时脚本生成的 `.log` 文件统一放在 `logs/` 下，不要放在项目根目录。
- `runs/` 下时间戳范围为 `20261123` 至 `20261202` 的目录，以及 `runs/capture_bonus_experiments/`、`runs/experiment_suites/`，均为已复制到本机的 Windows 历史训练和测试记录；奖金实验内部也包含 `20261203` 的 run。
- `runs/linux_smoke/` 是 Linux 适配时生成的短训练与评测验证记录。区分历史实验的运行平台与当前文件保存位置，复制到 Linux 不代表已在 Linux 上重测。
