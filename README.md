# terminal-rl

## 目标

训练一个面向 Terminal-Bench 2.0 的终端任务智能体。

正式路线：

1. 使用 SWE-Gym 作为训练环境。
2. 使用 Qwen3.5-4B 作为初始模型。
3. 先进行终端轨迹 SFT/RSFT。
4. 再进行基于可执行验证器奖励的 GRPO RL。
5. Terminal-Bench 2.0 只作为验证集，不参与训练。

## 本机配置

- GPU：8 x NVIDIA A800 80GB
- 初始模型：

```text
/j02054/workspace/homeaha/J03_beifen/way/projects/light-rl/ckpt/Qwen/Qwen3.5-4B
```

## 正式流程

### 1. 准备 Terminal-Bench 2.0 验证环境

目的：建立 held-out 评测基线。

执行内容：

1. 安装 Terminal-Bench 2.0。
2. 使用 Qwen3.5-4B 跑一次完整评测。
3. 记录 base model 准确率、超时率、失败类型。
4. 确认 Terminal-Bench 2.0 数据不进入训练流程。

输出：

```text
reports/tbench2_base_qwen35_4b.json
```

### 2. 准备 SWE-Gym 训练环境

目的：构建用于训练的可执行 SWE/terminal 任务环境。

执行内容：

1. 下载 SWE-Gym。
2. 准备任务仓库、Docker 环境和 verifier/test 脚本。
3. 确认每个任务可以 reset、执行命令、运行测试并返回结果。
4. 划分训练任务和内部验证任务。

输出：

```text
data/swegym/train.jsonl
data/swegym/valid.jsonl
```

### 3. 准备官方成功终端轨迹

目的：使用 SWE-Gym 官方现成成功轨迹，为 SFT/RSFT 准备初始训练样本。

优先使用：

```text
SWE-Gym/OpenHands-SFT-Trajectories
```

作为补充数据：

```text
SWE-Gym/OpenHands-Sampled-Trajectories
SWE-Gym/OpenHands-Verifier-Trajectories
SWE-Gym/MoatlessTools-Sampled-Trajectories
```

轨迹格式：

```text
任务说明
assistant: shell command
terminal: stdout/stderr
assistant: shell command
terminal: stdout/stderr
...
terminal: tests passed
```

执行内容：

1. 下载 `SWE-Gym/OpenHands-SFT-Trajectories`。
2. 检查字段格式、任务 ID、动作轨迹和终端观察。
3. 清洗过长输出、无效步骤和异常样本。
4. 转换为 LlamaFactory 可用的 SFT 数据格式。
5. 如数据量不足，再从 sampled trajectories 中筛选 verifier 通过的成功轨迹。

输出：

```text
data/sft/swegym_success_trajectories.jsonl
```

用 Hugging Face 国内镜像可以这样下，推荐 `hf-mirror.com`。

先设置镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

进入项目目录：

```bash
cd /j02054/workspace/yangyi/terminal-rl
mkdir -p data/swegym
```

下载 `SWE-Gym/OpenHands-SFT-Trajectories`：

```bash
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download SWE-Gym/OpenHands-SFT-Trajectories \
  --repo-type dataset \
  --local-dir data/swegym/OpenHands-SFT-Trajectories \
  --resume-download
```

补充数据也可以一起下：

```bash
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download SWE-Gym/OpenHands-Sampled-Trajectories \
  --repo-type dataset \
  --local-dir data/swegym/OpenHands-Sampled-Trajectories \
  --resume-download

HF_ENDPOINT=https://hf-mirror.com huggingface-cli download SWE-Gym/OpenHands-Verifier-Trajectories \
  --repo-type dataset \
  --local-dir data/swegym/OpenHands-Verifier-Trajectories \
  --resume-download

HF_ENDPOINT=https://hf-mirror.com huggingface-cli download SWE-Gym/MoatlessTools-Sampled-Trajectories \
  --repo-type dataset \
  --local-dir data/swegym/MoatlessTools-Sampled-Trajectories \
  --resume-download
```

如果想永久使用镜像：

```bash
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
source ~/.bashrc
```

下载完检查：

```bash
find data/swegym/OpenHands-SFT-Trajectories -maxdepth 2 -type f | head
```

如果 `huggingface-cli` 版本太老，先升级：

```bash
pip install -U huggingface_hub -i https://pypi.tuna.tsinghua.edu.cn/simple
```



### 4. 进行 SFT/RSFT

目的：让 Qwen3.5-4B 学会基本终端任务流程。

训练框架：

```text
LlamaFactory
```

初始模型：

```text
/j02054/workspace/homeaha/J03_beifen/way/projects/light-rl/ckpt/Qwen/Qwen3.5-4B
```

训练数据：

```text
data/sft/swegym_success_trajectories.jsonl
```

训练目标：

1. 学会查看文件和目录。
2. 学会运行测试。
3. 学会根据报错定位问题。
4. 学会编辑文件。
5. 学会反复测试直到任务完成。

输出：

```text
checkpoints/qwen35_4b_swegym_sft
```

### 5. 评测 SFT 模型

目的：确认 SFT 后模型在 Terminal-Bench 2.0 上是否提升。

执行内容：

1. 使用 `checkpoints/qwen35_4b_swegym_sft` 跑 Terminal-Bench 2.0。
2. 记录准确率、任务类别表现、平均轮数、超时率。
3. 与 base model 结果对比。

输出：

```text
reports/tbench2_sft_qwen35_4b.json
```

### 6. 构建 RL 终端环境

目的：为 GRPO RL 提供可交互环境和奖励函数。

环境接口：

```text
输入：任务说明 + 当前历史
动作：shell command 或文件编辑命令
观察：stdout/stderr/test result
终止：任务完成、超时、达到最大轮数
奖励：verifier/test 结果
```

奖励设计：

```text
全部测试通过：+1.0
部分测试通过：0.1 到 0.5
超时：-0.2
无效命令：小负分
环境崩溃：负分
```

输出：

```text
envs/swegym_terminal_env
```

### 7. 进行 GRPO RL

目的：通过可执行 verifier reward 优化终端任务能力。

初始模型：

```text
checkpoints/qwen35_4b_swegym_sft
```

训练环境：

```text
SWE-Gym train split
```

推荐初始参数：

```text
algorithm: GRPO
num_rollouts_per_prompt: 4
train_batch_size: 16-32
max_turns: 20
max_response_len: 2048-4096
max_context_len: 8192-16384
learning_rate: 5e-7 到 1e-6
```

输出：

```text
checkpoints/qwen35_4b_swegym_grpo
```

当前已落地第一版 SWE-Gym GRPO 环境骨架：

```text
terminal_rl/swegym_grpo/tasks.py      # JSONL 任务 schema
terminal_rl/swegym_grpo/protocol.py   # 从 assistant 文本解析 shell command
terminal_rl/swegym_grpo/runner.py     # 本地 workspace 复制、命令执行、verifier 执行
terminal_rl/swegym_grpo/reward.py     # verifier + shaped reward
terminal_rl/swegym_grpo/env.py        # Atropos BaseEnv 适配
configs/swegym_terminal_grpo_smoke.yaml
```

可执行任务 JSONL 初版字段：

```json
{
  "task_id": "task_name",
  "prompt": "Fix the failing tests...",
  "repo_path": "/path/to/repo",
  "setup_cmd": "pip install -e .",
  "test_cmd": "pytest -q",
  "verifier_cmd": "pytest -q",
  "timeout_seconds": 60,
  "max_turns": 20
}
```

reward 规则：

```text
verifier 通过: 1.0
测试进展: 最高 +0.45，根据 pytest passed/failed 输出估计
运行测试: +0.05
查看仓库: +0.03
编辑文件: +0.05
无有效动作: -0.10
无效动作: -0.08/次
超时: -0.20
verifier 失败: -0.05
```

本地 reward smoke：

```bash
cd /j02054/workspace/yangyi/terminal-rl
PYTHONPATH=. python scripts/swegym_reward_smoke.py \
  --dataset examples/swegym_exec_tasks.example.jsonl \
  --workspace-root /tmp/swegym-smoke \
  --command "pytest -q"
```

模型驱动 rollout smoke：

```bash
cd /j02054/workspace/yangyi/terminal-rl

CUDA_VISIBLE_DEVICES=0 \
AGENT_ONE_LOCAL_MODEL_PATH=/j02054/workspace/yangyi/LlamaFactory/saves/qwen35-4b/merged/swegym_openhands_sft_success \
AGENT_ONE_LOCAL_MODEL_NAME=swegym-openhands-sft \
AGENT_ONE_LOCAL_MODEL_HOST=127.0.0.1 \
AGENT_ONE_LOCAL_MODEL_PORT=9001 \
AGENT_ONE_LOCAL_MODEL_MAX_TOKENS=128 \
  .venv-qwen35-sft/bin/python /j02054/workspace/yangyi/Agent-One/local_model_server.py
```

另一个 shell：

```bash
cd /j02054/workspace/yangyi/terminal-rl
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/swegym_model_rollout_smoke.py \
  --dataset examples/swegym_exec_tasks.example.jsonl \
  --task-id toy_pytest_fix \
  --base-url http://127.0.0.1:9001/v1 \
  --model swegym-openhands-sft \
  --workspace-root /tmp/swegym-model-rollout-smoke \
  --max-turns 4 \
  --max-tokens 160 \
  --temperature 0 \
  --output reports/swegym_model_rollout_smoke_4turn.json
```

当前 toy smoke 结果：

```text
2 turns: reward=-0.02，只完成 ls/cat，verifier 未过
4 turns: reward=1.0，模型用 sed 修复 math_utils.py，pytest 通过
```

注意：

```text
当前 vLLM 0.6.6.post1 不支持 Qwen3_5ForConditionalGeneration，
所以 Qwen3.5 rollout 暂时使用 Agent-One/local_model_server.py 的 Transformers 服务。

Atropos trainer 需要使用 terminal-rl/.venv-qwen35-sft 中的 torch；
atropos/.venv 的 torch 与当前 NVIDIA driver 不匹配。
```

Atropos env smoke 入口：

```bash
cd /j02054/workspace/yangyi/terminal-rl
PYTHONPATH=/j02054/workspace/yangyi/terminal-rl:/j02054/workspace/yangyi/atropos \
  /j02054/workspace/yangyi/atropos/.venv/bin/python \
  -m terminal_rl.swegym_grpo.env serve \
  --config configs/swegym_terminal_grpo_smoke.yaml
```

正式接 SWE-Gym 时，先把 train split 转成上面的 JSONL，其中 `repo_path`
指向每个任务 reset 后的仓库模板，`verifier_cmd` 指向官方 verifier/test 命令。

真实 SWE-Gym 元数据已下载到：

```text
data/swegym/SWE-Gym/data/train-00000-of-00001.parquet
```

它包含 2438 条任务，关键字段是：

```text
instance_id
repo
base_commit
problem_statement
test_patch
FAIL_TO_PASS
PASS_TO_PASS
```

把官方元数据转成可执行 manifest：

```bash
cd /j02054/workspace/yangyi/terminal-rl
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/prepare_swegym_exec_manifest.py \
  --input data/swegym/SWE-Gym/data/train-00000-of-00001.parquet \
  --output data/swegym/swegym_train_exec.sample5.jsonl \
  --repo-root /j02054/workspace/yangyi/terminal-rl/data/swegym/repos \
  --limit 5 \
  --include-pass-to-pass
```

如果某个 repo 需要安装依赖，可以加 `--setup-cmd`。例如当前真实 smoke：

```bash
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/prepare_swegym_exec_manifest.py \
  --input data/swegym/SWE-Gym/data/train-00000-of-00001.parquet \
  --output data/swegym/swegym_train_exec.moto7365_smoke.jsonl \
  --repo-root /j02054/workspace/yangyi/terminal-rl/data/swegym/repos \
  --limit 1 \
  --include-pass-to-pass \
  --setup-cmd 'python -m pip install -e .'
```

准备 per-task base commit checkout：

```bash
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/prepare_swegym_repos.py \
  --manifest data/swegym/swegym_train_exec.moto7365_smoke.jsonl \
  --task-id getmoto__moto-7365 \
  --skip-existing
```

当前真实 SWE-Gym smoke 状态：

```text
task_id: getmoto__moto-7365
repo: getmoto/moto
base_commit: 7f6c9cb1deafb280fe7fcc7551c38e397f11a706
setup: python -m pip install -e .; git apply test_patch
verifier: python -m pytest -q FAIL_TO_PASS PASS_TO_PASS

未修复代码: 1 failed, 1 passed, reward=0.175
应用官方 gold patch 后: 2 passed, reward=1.0
```

小批次真实任务准备示例，先用同一个 repo 的 8 条 `getmoto/moto`：

```bash
cd /j02054/workspace/yangyi/terminal-rl

PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/prepare_swegym_exec_manifest.py \
  --input data/swegym/SWE-Gym/data/train-00000-of-00001.parquet \
  --output data/swegym/swegym_train_exec.getmoto_8.jsonl \
  --repo-root /j02054/workspace/yangyi/terminal-rl/data/swegym/repos \
  --repo getmoto/moto \
  --limit 8 \
  --include-pass-to-pass \
  --setup-cmd 'python -m pip install -e .'
```

为了避免每个任务都从 GitHub 重新 clone，先建一个本地 bare cache。
如果已有同 repo 的 checkout，可以直接用它创建：

```bash
git clone --mirror \
  data/swegym/repos/getmoto__moto-7365 \
  data/swegym/repo_cache/getmoto__moto.git
```

批量准备 repo checkout：

```bash
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/prepare_swegym_repos.py \
  --manifest data/swegym/swegym_train_exec.getmoto_8.jsonl \
  --cache-root data/swegym/repo_cache \
  --skip-existing
```

校验 manifest：

```bash
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/validate_swegym_exec_tasks.py \
  --dataset data/swegym/swegym_train_exec.getmoto_8.jsonl \
  --check-repos \
  --check-verifier
```

当前已准备好的 8 条任务：

```text
getmoto__moto-7365
getmoto__moto-6920
getmoto__moto-5876
getmoto__moto-5085
getmoto__moto-6709
getmoto__moto-7082
getmoto__moto-5212
getmoto__moto-5386
```

实际跑 batch rollout 前，需要安装 `moto` 的 service extras。只用 `pip install -e .`
会导致部分 verifier exit=4，例如缺 `docker`、`jose`。当前可用的小批次 manifest：

```text
data/swegym/swegym_train_exec.getmoto_8_alldeps.jsonl
```

生成命令：

```bash
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/prepare_swegym_exec_manifest.py \
  --input data/swegym/SWE-Gym/data/train-00000-of-00001.parquet \
  --output data/swegym/swegym_train_exec.getmoto_8_alldeps.jsonl \
  --repo-root /j02054/workspace/yangyi/terminal-rl/data/swegym/repos \
  --repo getmoto/moto \
  --limit 8 \
  --include-pass-to-pass \
  --setup-cmd 'python -m pip install -e .[all] -r requirements-tests.txt sure'
```

前三条 verifier baseline：

```text
getmoto__moto-7365: exit=1, reward=0.175
getmoto__moto-6920: exit=1, reward=0.34375
getmoto__moto-5876: exit=1, reward=0.25
```

前三条 SFT 模型 rollout：

```bash
PYTHONPATH=. .venv-qwen35-sft/bin/python scripts/swegym_batch_rollout.py \
  --dataset data/swegym/swegym_train_exec.getmoto_8_alldeps.jsonl \
  --limit 3 \
  --base-url http://127.0.0.1:9001/v1 \
  --model swegym-openhands-sft \
  --workspace-root /tmp/swegym-getmoto3-alldeps-rollout \
  --max-turns 6 \
  --max-tokens 256 \
  --temperature 0 \
  --output reports/swegym_getmoto3_alldeps_rollout.jsonl
```

结果：

```text
success_count: 0/3
mean_reward: 0.28625
getmoto__moto-7365: reward=0.205
getmoto__moto-6920: reward=0.37375
getmoto__moto-5876: reward=0.28
```

### 8. 周期性验证 Terminal-Bench 2.0

目的：监控 RL 是否提升 held-out 终端任务能力。

验证节点：

```text
base model
SFT checkpoint
RL step 50
RL step 100
RL step 200
RL step 500
```

记录指标：

```text
overall accuracy
accuracy by category
average turns
average runtime
timeout rate
environment failure rate
test pass rate
```

输出：

```text
reports/tbench2_rl_step_*.json
```

## 数据隔离要求

Terminal-Bench 2.0 严格只用于验证。

禁止：

1. 使用 Terminal-Bench 2.0 任务训练。
2. 使用 Terminal-Bench 2.0 轨迹训练。
3. 使用 Terminal-Bench 2.0 答案构造 reward。
4. 根据 Terminal-Bench 2.0 单题结果手工调训练数据。

允许：

1. 记录整体准确率。
2. 记录类别级别表现。
3. 记录失败类型统计。
4. 用统计结果指导下一阶段训练数据方向。

## 当前执行顺序

1. 搭建 Terminal-Bench 2.0 验证环境。
2. 跑 Qwen3.5-4B base baseline。
3. 搭建 SWE-Gym 训练环境。
4. 下载并清洗 SWE-Gym 官方成功轨迹。
5. 进行 SFT/RSFT。
6. 跑 Terminal-Bench 2.0 SFT 验证。
7. 构建 SWE-Gym terminal RL 环境。
8. 进行 GRPO RL。
9. 周期性跑 Terminal-Bench 2.0 验证。
