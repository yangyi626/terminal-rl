# Result

端侧模型

| 编号 | 方法 / Harness        |     All |    Easy | Medium |   Hard |
| ---- | --------------------- | ------: | ------: | -----: | -----: |
| 1    | qwen3.6 plus          |         | 100.00% | 74.55% |        |
| 2    | qwen3.5-4b            |  30.34% |  75.00% | 40.00% |  6.67% |
| 3    | qwen3.5-9b            |  26.97% |  50.00% | 38.18% |  3.33% |
| 4    | qwen3.5-27b           |         |         |        |        |
| 5    | qwen3.5-4b-swe-sft    |  29.21% |  50.00% | 40.00% |  6.67% |
| 6    | qwen3.5-4b-swe-sft-rl | 29.21%* |  25.00% | 43.64% | 3.33%* |

注：All 按 4 Easy + 55 Medium + 30 Hard 加权统计；qwen3.5-4b-sft-swe-rl 的 Hard/All 当前合并了 `tb_4b_rl_hard_all_v1_rerun_errors` 已完成结果，rerun 仍在运行中。

# SWE-Gym RL 数据与奖励设计摘要

## 数据路径

当前 RL 训练使用的任务 manifest：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.getmoto_all343_alldeps.jsonl
```

该文件包含 **343 条可执行 SWE-Gym 任务**，全部来自 `getmoto/moto` 仓库。

全量 SWE-Gym RL manifest 已生成：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.all2438_alldeps.jsonl
```

该文件包含 **2438 条 SWE-Gym train 任务**，不再按 repo 过滤。

全 repo pilot manifest：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.allrepo11_pilot_alldeps.jsonl
```

该文件包含 **11 条任务**，每个 repo 各取 1 条，用于验证 clone、checkout、test patch 和 verifier 基础流程。

SWE-Gym 原始训练数据：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/SWE-Gym/data/train-00000-of-00001.parquet
/j02054/workspace/yangyi/terminal-rl/data/swegym/SWE-Gym/train.parquet
```

原始训练集大小：**2438 条任务**。

SFT 轨迹数据：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/OpenHands-SFT-Trajectories/data/train.success.oss-00000-of-00001.parquet
```

SFT 数据大小：**491 条成功轨迹**。

## RL 任务筛选标准

当前已完成训练的 RL manifest 从 SWE-Gym train 中按以下条件筛选：

```text
repo == getmoto/moto
```

筛选后的任务统计：

```text
任务总数: 343
包含 FAIL_TO_PASS 测试: 343 / 343
包含 test_patch: 343 / 343
本地 repo checkout 已准备: 343 / 343
包含 setup command: 343 / 343
包含 PASS_TO_PASS 测试: 324 / 343
```

每条任务都指向一个本地仓库 checkout：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/repos/
```

每个仓库会 reset 到该任务对应的 `base_commit`。最终 verifier 会运行：

```text
FAIL_TO_PASS + PASS_TO_PASS
```

依赖安装命令：

```bash
python -m pip install -e .[all] -r requirements-tests.txt sure
```

## 全量 RL 推进状态

SWE-Gym train 总 repo 数：

```text
11
```

repo 分布：

```text
pandas-dev/pandas: 737
Project-MONAI/MONAI: 374
getmoto/moto: 343
python/mypy: 257
iterative/dvc: 225
dask/dask: 145
modin-project/modin: 107
pydantic/pydantic: 83
conan-io/conan: 75
facebookresearch/hydra: 66
bokeh/bokeh: 26
```

全量 manifest 统计：

```text
任务总数: 2438
包含 FAIL_TO_PASS 测试: 2438 / 2438
包含 test_patch: 2438 / 2438
包含 setup command: 2438 / 2438
包含 PASS_TO_PASS 测试: 2228 / 2438
```

当前已经准备好的本地 checkout：

```text
getmoto/moto 全部 343 条
11-repo pilot 每个 repo 1 条
```

11-repo pilot 已通过结构校验：

```text
task_count: 11
missing_repo_count: 0
missing_verifier_count: 0
```

轻量 repo 准备脚本：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/prepare_swegym_repos_light.py
```

该脚本使用普通 clone 和按需 checkout，避免对每个 repo 做完整 mirror clone，更适合多 repo 全量准备。

下一步需要为不同 repo 设计 repo-specific setup command，并做 verifier baseline。当前全量 manifest 暂时沿用了 getmoto 的依赖安装命令，不应直接用于正式全量 RL。

## 奖励设计

奖励代码位置：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/reward.py
```

整体原则：**最终 verifier 成功优先，过程奖励辅助**。

如果最终 verifier 通过：

```text
reward = 1.0
reason = verifier_passed
```

如果最终 verifier 失败，则使用过程信号给部分分：

```text
reward =
  test_progress
  + test_command_bonus
  + inspect_bonus
  + edit_bonus
  - penalties
```

默认奖励权重：

```text
success_reward = 1.0
test_progress_max = 0.45
test_command_bonus = 0.05
inspect_bonus = 0.03
edit_bonus = 0.05
no_edit_penalty = 0.05
no_action_penalty = 0.10
invalid_action_penalty = 0.08
timeout_penalty = 0.20
failed_verifier_penalty = 0.05
min_reward = -0.5
max_reward = 1.0
```

测试进度会从测试输出中解析，例如：

```text
3 passed, 1 failed
```

计算公式：

```text
progress = passed / (passed + failed)
test_progress = progress * 0.45
```

注意：只有模型执行过编辑动作，才会给 `test_progress` 分。只跑测试但不改代码，不会获得测试进度奖励。

动作类型识别：

```text
查看代码: ls, cat, sed -n, grep, rg, find, pwd, git diff, git status
编辑代码: apply_patch, sed -i, python <<, perl -i, tee, mv, cp, touch
运行测试: pytest, tox, npm test, go test, cargo test
```

失败 verifier 的奖励例子：

```text
测试输出: 1 passed, 1 failed

test_progress = 0.5 * 0.45 = 0.225
inspect = 0.03
edit = 0.05
test_command = 0.05
failed_verifier = -0.05

reward = 0.305
```

这个设计的目标是：强奖励真正修好任务，同时鼓励模型形成稳定的工程闭环：

```text
查看代码 -> 编辑代码 -> 运行测试 -> 通过 verifier
```
