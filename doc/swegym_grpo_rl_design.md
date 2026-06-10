# SWE-Gym GRPO RL 任务设计

本文档说明当前 `terminal-rl` 中 SWE-Gym GRPO 强化学习任务的设计，包括任务输入输出、环境交互、reward、训练数据流和模型保存方式。

## 目标

当前 RL 的目标是让 SFT 后的 Qwen3.5-4B 模型继续学习真实软件工程终端任务：

1. 读取 issue/problem statement。
2. 在给定代码仓库中通过 shell 命令探索代码。
3. 编辑文件修复 bug。
4. 运行相关测试。
5. 根据可执行 verifier 的结果获得 reward。
6. 使用 GRPO 更新 LoRA adapter。

Terminal-Bench 2.0 后续作为 held-out 验证集；当前训练环境使用 SWE-Gym 任务，不把 Terminal-Bench 数据放进训练。

## 当前模型与框架

初始策略模型是已经完成 SFT 并 merge 的完整模型：

```text
/j02054/workspace/yangyi/LlamaFactory/saves/qwen35-4b/merged/swegym_openhands_sft_success
```

RL 训练使用 Atropos 的 GRPO trainer，当前以 LoRA 方式训练：

```text
weight_bridge_mode: lora_only
lora_r: 8
lora_alpha: 16
```

由于当前 vLLM 版本不支持本地 Qwen3.5 架构，rollout 暂时使用：

```text
/j02054/workspace/yangyi/Agent-One/local_model_server.py
```

该 server 提供类 vLLM 的 `/generate` 接口，并返回 token logprobs。GRPO 必须拿到生成时的 `inference_logprobs`，所以普通 OpenAI chat endpoint 不够。

## 任务输入

RL 环境读取 JSONL 任务清单，每一行是一个可执行 SWE-Gym 任务。当前 smoke 数据是：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.getmoto_8_alldeps.jsonl
```

任务 schema 对应 `terminal_rl/swegym_grpo/tasks.py` 中的 `SwegymTask`：

```json
{
  "task_id": "getmoto__moto-7365",
  "prompt": "用户 issue / problem statement",
  "repo_path": "/path/to/prepared/repo",
  "setup_cmd": [
    "python -m pip install -e .[all] -r requirements-tests.txt sure",
    "git apply --whitespace=nowarn /path/to/test.patch"
  ],
  "verifier_cmd": "python -m pytest -q ...",
  "timeout_seconds": 300,
  "max_turns": 20,
  "metadata": {
    "repo": "getmoto/moto",
    "base_commit": "...",
    "fail_to_pass": ["..."],
    "pass_to_pass": ["..."]
  }
}
```

核心字段含义：

| 字段 | 含义 |
| --- | --- |
| `task_id` | 任务唯一 ID |
| `prompt` | 给模型看的任务说明，即 issue/problem statement |
| `repo_path` | 已准备好的源码仓库路径 |
| `setup_cmd` | 每个 rollout workspace 初始化后执行的命令 |
| `test_cmd` | 可选测试命令 |
| `verifier_cmd` | reward 使用的最终验证命令，优先级高于 `test_cmd` |
| `timeout_seconds` | 单条 shell 命令超时时间 |
| `max_turns` | 单个 rollout 最多交互轮数 |
| `metadata` | repo、base commit、测试 patch 等辅助信息 |

## 环境初始化

环境入口是：

```text
terminal_rl/swegym_grpo/env.py
```

每次 rollout 开始时，`LocalTaskRunner` 会：

1. 在 `workspace_root` 下创建一个独立 workspace。
2. 从 `repo_path` 复制代码仓库，忽略 `.git`、`__pycache__`、`.pytest_cache`。
3. 执行 `setup_cmd`，例如安装依赖、应用 SWE-Gym test patch。
4. 把任务 prompt 交给模型，开始终端交互。

workspace 默认位置：

```text
/tmp/swegym-getmoto8-grpo-workspaces
```

## 模型输入

每条 rollout 的初始 messages 由 system prompt 和任务 prompt 组成。

system prompt 当前是：

````text
You are a terminal coding agent. Work by issuing exactly one shell command per assistant turn.
Prefer this format:
```bash
your command here
```
Inspect the repository, edit files when needed, run tests, and stop with <final_answer>done</final_answer> only when the task is complete.
````

user prompt 是 SWE-Gym 的 problem statement，例如：

```text
DynamoDB's update_item performs floating-point arithmetic with mock table created via boto3
...
You are in the repository root. Modify the code to solve the issue, then run the relevant tests.
```

之后每轮会追加终端观察：

```text
Observation: exit_code=0
STDOUT:
...
STDERR:
...
```

如果是最终 verifier，会追加：

```text
Verifier: exit_code=1
STDOUT:
...
STDERR:
...
```

## 模型输出与动作协议

模型每个 assistant turn 需要输出一个 shell command。环境会从 assistant 文本中解析动作，解析逻辑在：

```text
terminal_rl/swegym_grpo/protocol.py
```

支持的输出格式包括：

```bash
pytest -q tests/test_x.py
```

或者：

```json
{"cmd": "pytest -q tests/test_x.py"}
```

或者：

```text
COMMAND: pytest -q tests/test_x.py
```

结束标记包括：

```text
<final_answer>done</final_answer>
<finish>
final answer:
```

如果模型没有输出可解析命令，环境会记录一次 invalid action，并返回：

```text
Observation: no valid shell command was found. Emit exactly one command.
```

## 环境输出给 Trainer 的数据

Atropos 环境的 `collect_trajectories` 会为同一个任务采样 `group_size` 条 rollout。当前 smoke 配置：

```yaml
group_size: 2
```

每个 group 返回一个 `ScoredDataGroup`，核心字段如下：

| 字段 | 含义 |
| --- | --- |
| `tokens` | 每条 rollout 的 token ids |
| `masks` | 训练 mask，标记哪些 token 参与 loss |
| `inference_logprobs` | rollout 模型生成时的 logprobs |
| `scores` | reward 分数 |
| `messages` | 可选，完整对话轨迹 |
| `group_overrides.task_id` | 当前 SWE-Gym 任务 ID |
| `overrides.reward_reason` | reward 分解说明 |

`inference_logprobs` 很关键。GRPO loss 需要比较当前策略和采样时策略的概率比：

```text
ratio = exp(current_logprob - inference_logprob)
```

因此环境通过 Atropos `managed_server` 调用 `/generate`，从 server state 中取：

```text
node.tokens
node.masked_tokens
node.logprobs
```

## Reward 设计

reward 实现在：

```text
terminal_rl/swegym_grpo/reward.py
```

总原则：

1. verifier 通过时给满分。
2. verifier 未通过时，用测试进度和行为信号给部分分。
3. 无动作、非法动作、超时、verifier 失败给惩罚。
4. 最终 reward clamp 到固定范围。

默认配置：

| 项 | 默认值 | 含义 |
| --- | ---: | --- |
| `success_reward` | `1.0` | verifier 通过直接给 1 |
| `test_progress_max` | `0.45` | 测试通过比例最多贡献 0.45 |
| `test_command_bonus` | `0.05` | 执行过测试命令的 bonus |
| `inspect_bonus` | `0.03` | 执行过查看代码命令的 bonus |
| `edit_bonus` | `0.05` | 执行过编辑命令的 bonus |
| `no_action_penalty` | `0.10` | 全程没有有效命令的惩罚 |
| `invalid_action_penalty` | `0.08` | 每次非法动作的惩罚 |
| `timeout_penalty` | `0.20` | 命令或 verifier 超时惩罚 |
| `failed_verifier_penalty` | `0.05` | verifier 未通过惩罚 |
| `min_reward` | `-0.5` | 最低分 |
| `max_reward` | `1.0` | 最高分 |

### 成功奖励

如果 verifier exit code 为 0 且没有超时：

```text
reward = 1.0
reason = verifier_passed
```

### 部分奖励

如果 verifier 不通过，则从执行轨迹中提取信号。

测试进度来自常见 pytest 输出：

```text
1 failed, 1 passed
```

会解析 passed/failed 数量：

```text
progress = passed / (passed + failed)
reward_component = progress * test_progress_max
```

行为 bonus：

| 行为 | 命令模式 |
| --- | --- |
| 测试 | `pytest`, `tox`, `npm test`, `go test`, `cargo test` 等 |
| 探查 | `ls`, `cat`, `sed -n`, `grep`, `rg`, `find`, `pwd`, `git diff`, `git status` |
| 编辑 | `apply_patch`, `sed -i`, `python <<`, `perl -i`, `tee`, `mv`, `cp`, `touch` |

一个真实 smoke 里的 reward 例子：

```text
reward = 0.205
reason = test_progress=0.225;inspect=0.030;failed_verifier=-0.050
```

含义是：

```text
测试部分通过贡献 0.225
执行过 inspect 命令贡献 0.030
verifier 失败扣 0.050
最终分数 0.205
```

## GRPO 训练流程

当前完整链路如下：

```text
SWE-Gym task JSONL
  -> SwegymTerminalEnv
  -> local rollout server /generate
  -> terminal command execution
  -> verifier_cmd
  -> reward
  -> Atropos API queue
  -> GRPO trainer
  -> LoRA adapter checkpoint
```

运行脚本：

```text
scripts/run_swegym_grpo_smoke.sh
```

核心服务：

| 服务 | 默认端口 | 作用 |
| --- | ---: | --- |
| Atropos API | `8000` | 环境和 trainer 之间的队列 |
| rollout server | `9001` | 模型生成和 logprobs |
| SWE-Gym env | 无固定端口 | 采样 rollout、执行命令、算 reward |
| trainer | 无固定端口 | 拉 batch 做 GRPO 更新 |

当前 smoke 成功命令使用过的关键参数：

```bash
SWEGYM_GRPO_CONFIG_PATH=/j02054/workspace/yangyi/terminal-rl/configs/swegym_getmoto8_grpo_smoke.yaml
SWEGYM_GRPO_DATASET=/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.getmoto_8_alldeps.jsonl
SWEGYM_TRAINING_STEPS=1
SWEGYM_TRAIN_BATCH_SIZE=2
SWEGYM_GRAD_ACCUM=1
SWEGYM_TRAIN_SEQ_LEN=8192
SWEGYM_WEIGHT_BRIDGE_MODE=lora_only
SWEGYM_LORA_R=8
SWEGYM_LORA_ALPHA=16
SWEGYM_TRAIN_CUDA_VISIBLE_DEVICES=1
SWEGYM_VLLM_CUDA_VISIBLE_DEVICES=0
```

注意：Atropos API 的 trainer `batch_size` 按 sequence 数计算。当前 `group_size=2`，所以：

```text
batch_size=2
```

表示一个 SWE-Gym group 就可以触发一次 trainer update；

```text
batch_size=4
```

表示需要攒两个 SWE-Gym group，真实 verifier 较慢时看起来会等待更久。

## 当前 Smoke 结果

已跑通的一轮：

```text
logs/swegym_getmoto8_grpo_lora_smoke_bsz2/20260605_085116
```

关键日志：

```text
Step 1/1
[Data] inference_logprobs found in batch
Loss: 0.000000
GRPO: ratio=1.002, clipped=0.0%
Saving LoRA adapter ...
Adapter saved.
Training finished.
```

输出 checkpoint：

```text
/j02054/workspace/yangyi/terminal-rl/trained_model_checkpoints/swegym_getmoto8_grpo_lora_smoke_bsz2
```

包含：

```text
final_adapter/adapter_model.safetensors
final_adapter/adapter_config.json
tokenizer/tokenizer.json
tokenizer/tokenizer_config.json
tokenizer/chat_template.jinja
```

日志中的：

```text
[LORA] Hot-swap failed: {"detail":"Not Found"}
```

目前是预期现象。原因是当前 rollout server 是本地 Transformers server，只实现了生成和 logprobs，没有实现 vLLM 的 LoRA 热更新接口。adapter 已经保存，不影响本次 GRPO smoke 的有效性。

## 轨迹保存

环境可以把 rollout 轨迹写到 JSONL：

```text
logs/<run_name>/<run_id>/trajectories.jsonl
```

每行包括：

```json
{
  "task_id": "getmoto__moto-7365",
  "sample_index": 0,
  "reward": 0.205,
  "reward_reason": "test_progress=0.225;inspect=0.030;failed_verifier=-0.050",
  "messages": [...]
}
```

这些轨迹可用于：

1. 分析 reward 是否合理。
2. 看模型是否真的执行了命令。
3. 筛选成功或高分轨迹用于后续 RSFT。
4. 诊断 verifier、依赖安装和动作协议问题。

## 扩大训练建议

从 smoke 进入正式 RL 时，建议按以下顺序扩大：

1. 固定 `group_size=2`，先把 `training_steps` 从 1 提到 10。
2. 确认每步都有 `inference_logprobs found in batch`。
3. 增加任务数量，从 getmoto 8 个任务扩到更多 SWE-Gym 仓库。
4. 把 `max_turns` 从 3 提高到 8、12、20，给模型更多修复空间。
5. 再考虑把 `group_size` 从 2 提到 4，提高 GRPO advantage 质量。
6. 如果使用真实 vLLM 支持 Qwen3.5 后，再启用 LoRA hot-swap，提高在线训练一致性。

建议先保持保守参数：

```text
batch_size = group_size
gradient_accumulation_steps = 1
seq_len = 8192
max_generation_tokens = 256 或 512
lr = 5e-7
```

原因是 SWE-Gym verifier 很慢，真实瓶颈往往不是 GPU，而是每个 workspace 的依赖安装和测试执行。

## 主要风险点

1. **reward 稀疏**：很多任务 verifier 失败，reward 主要来自测试进度和行为 shaping。
2. **环境慢**：每个 task 需要复制 repo、安装依赖、运行 pytest。
3. **模型动作不稳定**：如果模型输出解释而非命令，会触发 invalid action。
4. **logprob 对齐**：GRPO 必须使用 rollout 生成时的 token/logprob，不能训练后重新 tokenize 替代。
5. **hot-swap 缺失**：当前 local server 不支持在线 LoRA 更新，多步训练时 rollout policy 可能落后于 trainer。

## 后续可改进点

1. 给 `local_model_server.py` 增加 LoRA adapter 加载或 hot-swap 接口。
2. 加入 workspace 缓存，减少重复 `pip install` 时间。
3. 增加 reward 中的 patch quality 信号，例如是否修改了相关文件、是否减少失败测试数。
4. 对过长 stdout/stderr 做更智能摘要，减少 context 浪费。
5. 记录每轮命令、耗时和 verifier 输出到结构化报告。
6. 扩展到更多 SWE-Gym 仓库，避免只在 getmoto 上过拟合。
