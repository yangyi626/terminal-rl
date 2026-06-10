# SWE-Gym GRPO 升级 OPD 实施计划（方式 A）

本文档用于后续推进：在当前已经完成的 SWE-Gym GRPO/RL 基础上，加入 OpenClaw-RL 风格的 OPD。当前先做 **方式 A**：复用 Atropos 现有 OPD KL loss，不先重写 trainer 的 directional OPD loss。

## 1. 目标

在当前链路：

```text
SFT merged model -> SWE-Gym GRPO -> GRPO LoRA / merged RL model
```

基础上升级为：

```text
merged RL model
  -> SWE-Gym rollout
  -> reward / advantage
  -> teacher top-k distillation data
  -> GRPO loss + OPD KL loss
  -> OPD/GRPO LoRA
  -> final merged model
```

核心思想：

```text
GRPO:
  根据 reward 鼓励高分轨迹、抑制低分轨迹。

OPD:
  在当前 on-policy 轨迹上，让 student 的 token 分布靠近 teacher。

OpenClaw-lite:
  利用 terminal/test/verifier 的 next-state 信息构造 hindsight hint，
  teacher 在增强上下文下给 top-k token 分布，
  student 用现有 Atropos OPD KL loss 学这个分布。
```

## 2. 当前项目支持情况

### 2.1 Atropos trainer 已支持 OPD loss

位置：

```text
/j02054/workspace/yangyi/atropos/example_trainer/training.py
```

已有逻辑：

```text
policy_loss = GRPO/PPO-style loss
opd_loss = KL(teacher_probs || student_probs)
total_loss = policy_loss + distill_coef * opd_loss
```

命令行参数已存在：

```bash
--distill-enabled
--distill-coef
--distill-temperature
```

位置：

```text
/j02054/workspace/yangyi/atropos/example_trainer/cli.py
```

### 2.2 Atropos data pipeline 已支持 distill 字段

位置：

```text
/j02054/workspace/yangyi/atropos/example_trainer/data.py
```

它会读取：

```text
distill_token_ids
distill_logprobs
```

并转换为：

```text
distill_token_id_batches: [batch, seq_len, top_k]
distill_logprob_batches: [batch, seq_len, top_k]
```

### 2.3 terminal-rl 当前还没有填 OPD 数据

位置：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/env.py
```

当前返回：

```python
"distill_token_ids": [],
"distill_logprobs": [],
```

因此现在直接打开：

```bash
--distill-enabled --distill-coef 0.05
```

不会真正产生 OPD 训练信号，`opd_loss` 会是 0 或没有有效 token。

## 3. 方式 A 的设计

方式 A 不改 Atropos trainer 的 loss 结构，只补齐环境侧数据。

### 3.1 Student

student 使用当前训练好的 RL 模型作为初始化。

推荐路径：

```text
先把已有 GRPO LoRA merge 成完整模型
再将 merged RL model 作为 SWEGYM_GRPO_MODEL_PATH
```

原因：

```text
当前 Atropos LoRA trainer 没有明确暴露“加载已有 LoRA adapter 继续训练”的参数。
使用 merged RL model 作为新 base 更简单、更稳。
```

### 3.2 Teacher

teacher 是冻结模型，只提供 token 分布，不更新参数。

可选方案：

```text
方案 1: SFT merged model
  作用：防止 RL 继续训练时偏离 terminal agent 基础格式。

方案 2: 上一版 RL merged model
  作用：稳定继续训练，防止 catastrophic forgetting。

方案 3: 更强的同 tokenizer Qwen 模型
  作用：引入更强指导。
```

要求：

```text
teacher 和 student 必须使用兼容 tokenizer。
当前 Atropos OPD 直接把 teacher token id 当作 student vocab id 使用。
```

### 3.3 Hindsight hint

OpenClaw-RL 的关键是利用 next-state signal。SWE-Gym 的 next state 包括：

```text
shell stdout/stderr
pytest 报错
verifier 输出
invalid action / timeout
git diff
```

方式 A 先实现轻量 hint：

```text
hint = f(task prompt, action, observation, verifier output)
```

第一版可以不接外部 judge，先用规则模板：

```text
如果 pytest 报错:
  提取失败测试名、异常类型、最后若干行 traceback。

如果 no edit:
  hint = "The previous trajectory did not edit files; the next action should inspect relevant failing tests and apply a minimal patch."

如果 invalid action:
  hint = "The assistant response was not a valid shell command. Use exactly one fenced bash command."

如果 verifier failed:
  hint = "The patch did not satisfy FAIL_TO_PASS/PASS_TO_PASS. Focus on the failing test output and avoid broad unrelated changes."
```

后续再升级为 judge LLM 生成自然语言 hint。

### 3.4 Teacher enhanced context

student 看到：

```text
system prompt + task prompt + historical messages
```

teacher 看到：

```text
system prompt + task prompt + historical messages + hindsight hint
```

注意：

```text
hindsight hint 只给 teacher，不给 student rollout。
否则就变成提示工程，不是 OPD。
```

### 3.5 OPD 数据格式

环境最终返回给 Atropos：

```python
ScoredDataGroup = {
    "tokens": [...],
    "masks": [...],
    "scores": [...],
    "inference_logprobs": [...],
    "distill_token_ids": [...],
    "distill_logprobs": [...],
}
```

其中：

```text
distill_token_ids:
  list[group_size][seq_len][top_k]

distill_logprobs:
  list[group_size][seq_len][top_k]
```

对于 prompt / 非训练位置：

```text
填空列表 []
或在 padding 后变成 -1 / -inf
```

对于生成 token 位置：

```text
填 teacher top-k token ids 和 top-k logprobs
```

## 4. 需要改的文件

### 4.1 新增 OPD 工具模块

建议新增：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/opd.py
```

职责：

```text
TeacherDistillClient:
  调用 teacher server / local teacher model，返回 top-k token ids/logprobs。

HindsightHintBuilder:
  从 command result、verifier result、reward reason 中生成 hint。

build_distill_arrays:
  把 teacher top-k 输出对齐到 trajectory tokens/masks。
```

第一版接口草案：

```python
class TeacherDistillClient:
    async def score_messages(
        self,
        messages: list[dict[str, str]],
        target_tokens: list[int],
        *,
        top_k: int,
    ) -> tuple[list[list[int]], list[list[float]]]:
        ...
```

### 4.2 修改 env.py

位置：

```text
/j02054/workspace/yangyi/terminal-rl/terminal_rl/swegym_grpo/env.py
```

新增配置：

```python
teacher_enabled: bool = False
teacher_base_url: str | None = None
teacher_model_name: str | None = None
teacher_tokenizer_name: str | None = None
teacher_top_k: int = 8
opd_hint_enabled: bool = True
opd_hint_max_chars: int = 4000
```

修改 `collect_trajectories`：

```text
1. rollout student 轨迹
2. 收集 reward / messages / node.tokens / node.masked_tokens
3. 如果 teacher_enabled:
     a. 构造 hindsight hint
     b. 构造 teacher enhanced messages
     c. 调 teacher 得到 top-k
     d. 写入 distill_token_ids/distill_logprobs
4. 返回 ScoredDataGroup
```

### 4.3 修改启动脚本

位置：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/run_swegym_grpo_smoke.sh
```

新增环境变量：

```bash
SWEGYM_OPD_ENABLED="${SWEGYM_OPD_ENABLED:-false}"
SWEGYM_OPD_DISTILL_COEF="${SWEGYM_OPD_DISTILL_COEF:-0.05}"
SWEGYM_OPD_DISTILL_TEMPERATURE="${SWEGYM_OPD_DISTILL_TEMPERATURE:-1.0}"
SWEGYM_TEACHER_BASE_URL="${SWEGYM_TEACHER_BASE_URL:-}"
SWEGYM_TEACHER_MODEL_NAME="${SWEGYM_TEACHER_MODEL_NAME:-}"
SWEGYM_TEACHER_TOP_K="${SWEGYM_TEACHER_TOP_K:-8}"
```

env 启动参数增加：

```bash
--env.teacher_enabled "${SWEGYM_OPD_ENABLED}"
--env.teacher_base_url "${SWEGYM_TEACHER_BASE_URL}"
--env.teacher_model_name "${SWEGYM_TEACHER_MODEL_NAME}"
--env.teacher_top_k "${SWEGYM_TEACHER_TOP_K}"
```

trainer 启动参数在 OPD 开启时增加：

```bash
--distill-enabled
--distill-coef "${SWEGYM_OPD_DISTILL_COEF}"
--distill-temperature "${SWEGYM_OPD_DISTILL_TEMPERATURE}"
```

### 4.4 可选新增 OPD 专用启动脚本

建议新增：

```text
/j02054/workspace/yangyi/terminal-rl/scripts/run_swegym_getmoto343_grpo_opd.sh
```

作用：

```text
专门记录 OPD 实验默认参数，不影响已有 GRPO-only 脚本。
```

默认：

```bash
SWEGYM_GRPO_MODEL_PATH=<merged RL model>
SWEGYM_OPD_ENABLED=true
SWEGYM_OPD_DISTILL_COEF=0.05
SWEGYM_OPD_DISTILL_TEMPERATURE=1.0
SWEGYM_TEACHER_TOP_K=8
```

## 5. Teacher logprobs 获取方案

这是最大工程风险，需要先 smoke。

### 5.1 首选：local transformers teacher scorer

优点：

```text
最容易做 teacher-forcing 打分。
可以直接拿 teacher logits，取 top-k。
对齐 tokens/masks 更可控。
```

缺点：

```text
需要额外 GPU/显存。
速度慢于 vLLM。
```

### 5.2 次选：vLLM teacher server

优点：

```text
推理快。
适合正式跑。
```

风险：

```text
需要确认当前 vLLM/OpenAI-compatible 接口是否能返回 teacher-forced top-k logprobs。
普通 chat completion 的 logprobs 通常只覆盖模型自己生成的 token，不一定能给任意 target token 序列逐位打分。
```

如果 vLLM 接口不满足，需要增加一个本地 scoring endpoint，或先用 local transformers 完成第一版。

## 6. 分阶段推进

### Phase 0：文档和开关设计

状态：本文档完成。

交付：

```text
明确方式 A 边界：
  复用 Atropos OPD KL loss
  不先改 directional OPD trainer
```

### Phase 1：plain OPD plumbing smoke

目标：

```text
不加 hindsight hint，先让 distill_token_ids/distill_logprobs 正常进入 trainer。
```

任务：

```text
1. 新增 opd.py 的 fake/local teacher scorer。
2. env.py 支持 teacher_enabled。
3. 返回非空 distill_token_ids/distill_logprobs。
4. trainer log 中出现:
   OPD: loss=..., tokens>0
```

验证：

```bash
SWEGYM_GRPO_DATASET=/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.getmoto_8_alldeps.jsonl \
SWEGYM_TRAINING_STEPS=1 \
SWEGYM_ENV_TOTAL_STEPS=1 \
SWEGYM_ENV_GROUP_SIZE=2 \
SWEGYM_OPD_ENABLED=true \
SWEGYM_OPD_DISTILL_COEF=0.05 \
bash /j02054/workspace/yangyi/terminal-rl/scripts/run_swegym_grpo_smoke.sh
```

通过标准：

```text
trainer 不报错
opd/token_count > 0
opd/loss > 0
GRPO policy_loss 仍正常
```

### Phase 2：加入规则 hindsight hint

目标：

```text
让 teacher 看到 terminal next-state signal。
```

任务：

```text
1. HindsightHintBuilder 从 action_results 和 verifier_result 提取 hint。
2. teacher enhanced messages 中加入 hint。
3. 保存 trajectories 时记录 hint，便于排查。
```

验证：

```text
检查 trajectories.jsonl:
  每条轨迹包含 reward_reason
  包含 opd_hint
  包含 distill token 数量统计
```

### Phase 3：小规模 OPD + GRPO

目标：

```text
getmoto_8 或 getmoto_50 上跑完整小实验。
```

建议参数：

```text
student:
  当前 merged RL model

teacher:
  SFT merged model 或上一版 RL merged model

distill_coef:
  0.03, 0.05 两档

distill_temperature:
  1.0

teacher_top_k:
  8
```

对比：

```text
GRPO-only baseline
GRPO + plain OPD
GRPO + hindsight OPD
```

### Phase 4：正式 getmoto343 OPD

目标：

```text
在 getmoto_all343_alldeps 上继续训练。
```

前置条件：

```text
1. Phase 3 不退化。
2. OPD token_count 稳定。
3. teacher scorer 吞吐可接受。
4. 训练日志中 policy_loss / opd_loss 比例合理。
```

## 7. 风险和注意事项

### 7.1 tokenizer 必须一致

当前 Atropos OPD 直接使用 teacher token id 作为 student vocab index。

如果 tokenizer 不一致：

```text
OPD loss 会学错 token。
```

### 7.2 distill_coef 不要过大

建议从：

```text
0.03 或 0.05
```

开始。

如果过大：

```text
teacher KL 会压住 GRPO reward 信号。
```

### 7.3 teacher-forcing logprobs 是关键

OPD 需要 teacher 在同一轨迹位置上的 token 分布。

如果只让 teacher 自己生成：

```text
长度和 token 位置可能无法对齐。
```

第一版优先做 local transformers scorer，保证对齐正确。

### 7.4 速度和显存

OPD 会额外跑 teacher。

成本约等于：

```text
student rollout + teacher scoring + trainer forward/backward
```

正式跑之前必须测吞吐。

### 7.5 Hindsight hint 不能泄漏给 student rollout

hint 只能给 teacher。

否则 student 在 rollout 时直接看到了未来反馈，训练设置就变了。

## 8. 完成标准

方式 A 完成的标准：

```text
1. terminal-rl env 能返回非空 distill_token_ids/distill_logprobs。
2. Atropos data.py 能产生 distill batches。
3. trainer 日志能看到 OPD loss 和 opd_token_count。
4. 1 step smoke 通过。
5. getmoto_8 完整训练通过。
6. 与 GRPO-only 对比没有明显退化。
7. 文档记录 student/teacher/checkpoint/参数。
```

## 9. 后续升级到方式 B

方式 A 跑通后，再考虑更接近 OpenClaw-RL 的方式 B：

```text
opd_advantage_t = teacher_logprob_t - student_old_logprob_t
opd_loss_t = - opd_advantage_t * current_logprob_t
```

这需要改 Atropos trainer，新增 token-level OPD advantage 字段。

方式 B 暂不在本阶段实现范围内。
