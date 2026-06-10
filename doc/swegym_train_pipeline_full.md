# SWE-Gym 训练完整流程

本文档说明当前 `/j02054/workspace/yangyi/terminal-rl` 项目的训练链路：从 SFT 到 GRPO/RL，再到模型 merge 和部署产物。

## 1. 总体框架

当前项目不是单一训练框架，而是三段式组合：

```text
LlamaFactory:
  负责 SFT，学习 OpenHands 成功轨迹

terminal-rl:
  负责 SWE-Gym 可执行环境、任务加载、shell 执行、verifier、reward

Atropos:
  负责 GRPO 训练，读取 rollout trajectories，更新 LoRA adapter
```

整体链路：

```text
Qwen3.5-4B 基座模型
  -> LlamaFactory SFT
  -> merge 成 SFT 完整模型
  -> terminal-rl + Atropos 做 GRPO
  -> 保存 GRPO LoRA adapter
  -> merge 成最终完整模型
  -> 压缩后用于 vLLM 部署
```

## 2. SFT 阶段

SFT 配置：

```text
/j02054/workspace/yangyi/LlamaFactory/examples/train_lora/qwen35_4b_swegym_openhands_sft.yaml
```

基座模型：

```text
/j02054/workspace/homeaha/J03_beifen/way/projects/light-rl/ckpt/Qwen/Qwen3.5-4B
```

SFT 数据：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/OpenHands-SFT-Trajectories/data/train.success.oss-00000-of-00001.parquet
```

数据量：

```text
491 条成功轨迹
```

SFT 作用：

```text
让模型先模仿成功 terminal agent 的行为：
读 issue -> 查代码 -> 改代码 -> 跑测试 -> 完成任务
```

关键参数：

```yaml
stage: sft
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target: all
template: qwen3_5_nothink
cutoff_len: 32768
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 1.0e-5
num_train_epochs: 3
bf16: true
flash_attn: sdpa
enable_liger_kernel: true
```

SFT 输出 LoRA：

```text
/j02054/workspace/yangyi/LlamaFactory/saves/qwen35-4b/lora/swegym_openhands_sft_success
```

SFT merge 后完整模型：

```text
/j02054/workspace/yangyi/LlamaFactory/saves/qwen35-4b/merged/swegym_openhands_sft_success
```

## 3. RL 数据构造

SWE-Gym 原始数据：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/SWE-Gym/data/train-00000-of-00001.parquet
```

原始数据量：

```text
2438 条任务
```

当前已训练的 RL 数据：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.getmoto_all343_alldeps.jsonl
```

数据量：

```text
343 条 getmoto/moto 可执行任务
```

全量 manifest 已生成：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.all2438_alldeps.jsonl
```

注意：全量 manifest 暂时不能直接正式 RL，因为不同 repo 需要不同依赖安装命令和 verifier baseline。

### 3.1 parquet 转 JSONL

转换脚本：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/prepare_swegym_exec_manifest.py
```

该脚本把 SWE-Gym 原始字段转换成可执行任务：

```text
instance_id -> task_id
problem_statement -> prompt
repo + base_commit -> 本地 repo checkout 信息
test_patch -> setup_cmd 中的 git apply
FAIL_TO_PASS + PASS_TO_PASS -> verifier_cmd
```

一条 RL 任务格式：

```json
{
  "task_id": "getmoto__moto-7365",
  "prompt": "issue / problem statement ...",
  "repo_path": "/j02054/workspace/yangyi/terminal-rl/data/swegym/repos/getmoto__moto-7365",
  "setup_cmd": [
    "python -m pip install -e .[all] -r requirements-tests.txt sure",
    "git apply --whitespace=nowarn /path/to/test.patch"
  ],
  "verifier_cmd": "python -m pytest -q FAIL_TO_PASS PASS_TO_PASS",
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

### 3.2 FAIL_TO_PASS 和 PASS_TO_PASS

```text
FAIL_TO_PASS:
  修复前失败、修复后应该通过的测试。
  用来判断 bug 是否真的修好。

PASS_TO_PASS:
  修复前本来就通过、修复后也应该继续通过的测试。
  用来防止模型为了修一个 bug 破坏已有功能。
```

最终 verifier 通常运行：

```bash
python -m pytest -q FAIL_TO_PASS PASS_TO_PASS
```

只有目标测试和回归测试都通过，才算真正成功。

## 4. repo 准备

repo 准备脚本：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/prepare_swegym_repos.py
```

作用：

```text
读取 manifest
clone GitHub repo
checkout 到每条任务对应的 base_commit
git clean -fdx
```

每条任务的 repo 会准备在：

```text
/j02054/workspace/yangyi/terminal-rl/data/swegym/repos/
```

这样每个 rollout 开始时，环境拿到的是“bug 尚未修复”的代码版本。

## 5. GRPO/RL 启动流程

当前 getmoto343 启动脚本：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/run_swegym_getmoto343_grpo.sh
```

它设置默认参数后调用：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/run_swegym_grpo_smoke.sh
```

该脚本会启动 4 个进程：

```text
1. Atropos API
2. rollout server
3. SWE-Gym env
4. GRPO trainer
```

### 5.1 关键参数

```bash
SWEGYM_GRPO_MODEL_PATH=/j02054/workspace/yangyi/LlamaFactory/saves/qwen35-4b/merged/swegym_getmoto50_grpo_editaction_v5rl_shortctx
SWEGYM_GRPO_DATASET=/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.getmoto_all343_alldeps.jsonl

SWEGYM_TRAINING_STEPS=343
SWEGYM_ENV_GROUP_SIZE=2
SWEGYM_ENV_BATCH_SIZE=2
SWEGYM_TRAIN_BATCH_SIZE=2
SWEGYM_TRAIN_SEQ_LEN=4096

SWEGYM_ENV_MAX_TURNS=4
SWEGYM_ENV_MAX_GENERATION_TOKENS=384
SWEGYM_ENV_TEMPERATURE=0.8
SWEGYM_ENV_TOP_P=0.95

SWEGYM_REWARD_NO_EDIT_PENALTY=0.12
SWEGYM_REWARD_EDIT_BONUS=0.08

SWEGYM_LR=5e-7
SWEGYM_LORA_R=8
SWEGYM_LORA_ALPHA=16
```

含义：

```text
training_steps=343:
  训练 343 step，基本对应 getmoto 343 条任务跑一轮。

group_size=2:
  同一个任务采样 2 条 rollout，GRPO 比较它们的 reward。

max_turns=4:
  每条 rollout 最多允许模型执行 4 轮 shell 命令。

train_seq_len=4096:
  GRPO 训练时保留的最大 token 长度。

lr=5e-7:
  RL 学习率较小，避免 reward 噪声把模型带崩。

lora_r=8, lora_alpha=16:
  RL 阶段只训练 LoRA adapter，不全参训练。
```

## 6. SWE-Gym 环境源码

环境入口：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/env.py
```

核心职责：

```text
读取任务 JSONL
创建 rollout workspace
复制 repo
执行 setup_cmd
调用模型生成 shell 命令
解析命令
执行命令
返回 Observation
最终运行 verifier
计算 reward
保存 trajectory
```

### 6.1 任务加载

`setup()` 中加载数据：

```python
self.tasks = load_tasks_jsonl(self.config.dataset)
```

`get_next_item()` 循环取任务：

```python
task = self.tasks[self.iter % len(self.tasks)]
self.iter += 1
```

### 6.2 采样 trajectories

Atropos trainer 需要数据时，会调用：

```python
collect_trajectories(item)
```

它会对同一任务采样 `group_size` 条 rollout：

```python
for sample_index in range(group_size):
    messages, reward, node = await self._rollout_one(task)
```

返回给 trainer 的核心字段：

```text
tokens:
  生成轨迹的 token ids

masks:
  哪些 token 参与训练 loss

scores:
  reward 分数

inference_logprobs:
  rollout 采样时每个 token 的 logprob

messages:
  完整对话轨迹，可用于调试
```

### 6.3 单条 rollout

`_rollout_one()` 流程：

```text
1. runner.start(task)
2. 构造 system prompt + task prompt
3. 调 rollout server 生成 assistant 命令
4. parse_terminal_action 解析命令
5. runner.run 执行命令
6. 把 Observation 追加回 messages
7. 重复最多 max_turns 轮
8. runner.verify 执行 verifier
9. score_terminal_session 计算 reward
10. 写 trajectories.jsonl
```

## 7. 命令协议

解析器：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/protocol.py
```

支持格式：

````text
```bash
pytest -q tests/test_x.py
```
````

```json
{"cmd": "pytest -q tests/test_x.py"}
```

```text
COMMAND: pytest -q tests/test_x.py
```

也支持裸命令：

```bash
pytest -q tests/test_x.py
```

结束标记：

```text
<final_answer>
<finish>
final answer:
```

如果模型没有输出可解析命令，会记录一次 invalid action。

## 8. 命令执行器

执行器：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/runner.py
```

`LocalTaskRunner.start()`：

```text
创建临时 workspace
从 repo_path 复制代码
忽略 .git、__pycache__、.pytest_cache
执行 setup_cmd
```

`LocalTaskRunner.run()`：

```python
subprocess.run(
    command,
    cwd=session.workdir,
    shell=True,
    capture_output=True,
    timeout=timeout,
)
```

因此模型输出的 shell 命令会真的在任务 repo 中执行。

`LocalTaskRunner.verify()`：

```text
执行 verifier_cmd 或 test_cmd
保存 verifier_result
```

## 9. Reward 设计

reward 代码：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/reward.py
```

总原则：

```text
verifier 通过时直接满分
verifier 不通过时用过程信号给部分分
非法动作、超时、不编辑要扣分
```

如果 verifier 通过：

```text
reward = 1.0
reason = verifier_passed
```

如果 verifier 失败：

```text
reward =
  test_progress
  + test_command_bonus
  + inspect_bonus
  + edit_bonus
  - penalties
```

默认权重：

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

当前 getmoto343 脚本覆盖：

```text
no_edit_penalty = 0.12
edit_bonus = 0.08
```

测试进度分：

```text
progress = passed / (passed + failed)
test_progress = progress * 0.45
```

重要细节：

```text
只有模型执行过编辑动作，才给 test_progress 分。
只跑测试但不改代码，不拿测试进度奖励。
```

示例：

```text
测试输出: 1 passed, 1 failed

test_progress = 0.5 * 0.45 = 0.225
inspect = 0.03
edit = 0.08
test_command = 0.05
failed_verifier = -0.05

reward = 0.305
```

## 10. GRPO trainer

trainer 入口：

```text
/j02054/workspace/yangyi/atropos/example_trainer/grpo.py
```

启动命令来自：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/run_swegym_grpo_smoke.sh
```

当前训练模式：

```text
weight_bridge_mode = lora_only
```

含义：

```text
冻结 base model
只训练 LoRA adapter
```

GRPO trainer 从 Atropos API 获取环境返回的数据：

```text
tokens
masks
scores
inference_logprobs
```

GRPO 训练直觉：

```text
同一个任务采样多条 rollout
高 reward 的轨迹以后更容易生成
低 reward 的轨迹以后更少生成
```

其中 `inference_logprobs` 用于计算采样策略和当前策略的概率比：

```text
ratio = exp(current_logprob - inference_logprob)
```

然后用 PPO/GRPO 风格的 clipping 更新 LoRA。

## 11. 轨迹与训练产物

每次 run 的日志目录：

```text
/j02054/workspace/yangyi/terminal-rl/logs/<RUN_NAME>/<RUN_ID>/
```

关键日志：

```text
atropos_api.log
rollout_server.log
env.log
trainer.log
trajectories.jsonl
manifest_validation.json
```

其中 `trajectories.jsonl` 最适合调试模型行为，包含：

```text
task_id
sample_index
reward
reward_reason
parse_reasons
invalid_actions
messages
```

GRPO LoRA checkpoint：

```text
/j02054/workspace/yangyi/terminal-rl/trained_model_checkpoints/
```

最终 merge 后完整模型：

```text
/j02054/workspace/yangyi/LlamaFactory/saves/qwen35-4b/merged/swegym_getmoto343_grpo_editaction_v5rl_shortctx
```

压缩包：

```text
/j02054/workspace/yangyi/LlamaFactory/saves/qwen35-4b/merged/swegym_getmoto343_grpo_editaction_v5rl_shortctx.tar.zst
```

## 12. 主调用链

完整源码调用链：

```text
run_swegym_getmoto343_grpo.sh
  -> run_swegym_grpo_smoke.sh
    -> validate_swegym_exec_tasks.py
    -> run-api
    -> local_model_server.py / vLLM
    -> terminal_rl.swegym_grpo.env serve
      -> setup()
      -> get_next_item()
      -> collect_trajectories()
        -> _rollout_one()
          -> runner.start()
          -> managed.chat_completion()
          -> parse_terminal_action()
          -> runner.run()
          -> runner.verify()
          -> score_terminal_session()
          -> write trajectories.jsonl
    -> example_trainer.grpo
      -> train_lora()
      -> save LoRA adapter
```

一句话总结：

```text
SFT 阶段让模型学会像 agent 一样操作终端；
GRPO 阶段让模型在真实 repo 中执行命令、修改代码、跑 pytest，
再根据 verifier reward 强化真正能修 bug 的行为。
```
