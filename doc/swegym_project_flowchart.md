# SWE-Gym 项目训练流程图

本文档用一张图串起当前项目从数据处理、SFT、GRPO/RL 到最终部署产物的完整链路。

## 总流程

```mermaid
flowchart TD
    A["Qwen3.5-4B 基座模型<br/>/j02054/workspace/homeaha/J03_beifen/way/projects/light-rl/ckpt/Qwen/Qwen3.5-4B"]

    SFTData["OpenHands 成功轨迹 SFT 数据<br/>train.success.oss-00000-of-00001.parquet<br/>491 条成功轨迹"]
    SFTCfg["LlamaFactory SFT 配置<br/>qwen35_4b_swegym_openhands_sft.yaml"]
    SFTTrain["LlamaFactory SFT<br/>LoRA 微调<br/>学习成功 terminal agent 行为"]
    SFTLora["SFT LoRA 输出<br/>LlamaFactory/saves/qwen35-4b/lora/swegym_openhands_sft_success"]
    SFTMerged["SFT merge 完整模型<br/>LlamaFactory/saves/qwen35-4b/merged/swegym_openhands_sft_success"]

    RawSWE["SWE-Gym 原始 train 数据<br/>train-00000-of-00001.parquet<br/>2438 条任务"]
    ManifestScript["prepare_swegym_exec_manifest.py<br/>parquet -> 可执行 JSONL manifest"]
    ManifestGetmoto["getmoto/moto RL manifest<br/>swegym_train_exec.getmoto_all343_alldeps.jsonl<br/>343 条可执行任务"]
    ManifestAll["全量 manifest<br/>swegym_train_exec.all2438_alldeps.jsonl<br/>2438 条任务"]
    RepoPrep["prepare_swegym_repos.py / light.py<br/>clone repo + checkout base_commit<br/>准备本地 bug 版本代码"]
    LocalRepos["本地任务 repo<br/>terminal-rl/data/swegym/repos/"]

    RLScript["RL 启动脚本<br/>run_swegym_getmoto343_grpo.sh<br/>-> run_swegym_grpo_smoke.sh"]
    API["Atropos API<br/>run-api<br/>接收环境轨迹并提供 batch"]
    Rollout["Rollout Server<br/>local_model_server 或 vLLM<br/>用当前模型采样多条轨迹<br/>记录 tokens / logprobs"]
    Env["terminal-rl SWE-Gym Env<br/>加载任务 + 执行 shell + verifier<br/>生成 ScoredDataGroup"]
    Reward["Reward<br/>verifier 通过 = 1.0<br/>否则按测试进度/查看/编辑/惩罚给部分分"]
    Trainer["Atropos example_trainer GRPO<br/>get_data -> advantage -> policy loss<br/>backward -> optimizer.step"]
    RLLora["GRPO LoRA adapter<br/>terminal-rl/trained_model_checkpoints/..."]
    Sync["同步新 LoRA 到 rollout server<br/>hot-swap / restart / merge 后部署"]
    RLMerged["GRPO merge 完整模型<br/>LlamaFactory/saves/qwen35-4b/merged/..."]
    Package["压缩包<br/>用于其他服务器 vLLM 部署"]

    A --> SFTTrain
    SFTData --> SFTTrain
    SFTCfg --> SFTTrain
    SFTTrain --> SFTLora --> SFTMerged

    RawSWE --> ManifestScript
    ManifestScript --> ManifestGetmoto
    ManifestScript --> ManifestAll
    ManifestGetmoto --> RepoPrep
    ManifestAll -. "待 repo-specific 依赖和 verifier baseline 完善" .-> RepoPrep
    RepoPrep --> LocalRepos

    SFTMerged --> RLScript
    ManifestGetmoto --> RLScript
    LocalRepos --> RLScript

    RLScript --> API
    RLScript --> Rollout
    RLScript --> Env
    RLScript --> Trainer

    SFTMerged --> Rollout
    Env --> Rollout
    Rollout --> Env
    Env --> Reward
    Reward --> API
    API --> Trainer
    Trainer --> RLLora
    RLLora --> Sync
    Sync --> Rollout
    RLLora --> RLMerged
    RLMerged --> Package
```

## 每一段负责什么

| 阶段 | 框架 / 模块 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- | --- |
| 数据处理 | `terminal-rl/scripts/prepare_swegym_exec_manifest.py` | SWE-Gym parquet | JSONL manifest | 把任务转成可执行格式 |
| repo 准备 | `prepare_swegym_repos.py` / `prepare_swegym_repos_light.py` | manifest | 本地 repo checkout | 准备每条任务的 bug 版本代码 |
| SFT | LlamaFactory | Qwen3.5-4B + OpenHands 成功轨迹 | SFT LoRA / SFT merged model | 先模仿成功 agent 行为 |
| Rollout | local server / vLLM | SFT/RL 当前模型 + SWE-Gym prompt | 多条 sampled trajectories | 同一任务采样 group，保留 token 和 logprob |
| 环境执行 | `terminal_rl.swegym_grpo.env` | 模型 action | verifier 结果 | 执行 shell、改代码、跑测试 |
| Reward | `terminal_rl.swegym_grpo.reward` | verifier 输出 / 行为日志 | reward score | 判断轨迹好坏 |
| GRPO | Atropos `example_trainer` | tokens + reward + old logprobs | GRPO LoRA adapter | 根据 advantage 更新模型 |
| 部署产物 | LlamaFactory merge / tar | GRPO LoRA + base/SFT model | merged model / tar 包 | 给其他服务器 vLLM 部署 |

## 当前主要数据路径

```text
SFT 数据:
/j02054/workspace/yangyi/terminal-rl/data/swegym/OpenHands-SFT-Trajectories/data/train.success.oss-00000-of-00001.parquet

SWE-Gym 原始数据:
/j02054/workspace/yangyi/terminal-rl/data/swegym/SWE-Gym/data/train-00000-of-00001.parquet

当前 RL 数据:
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.getmoto_all343_alldeps.jsonl

全量 manifest:
/j02054/workspace/yangyi/terminal-rl/data/swegym/swegym_train_exec.all2438_alldeps.jsonl

SFT 配置:
/j02054/workspace/yangyi/LlamaFactory/examples/train_lora/qwen35_4b_swegym_openhands_sft.yaml

RL 启动:
/j02054/workspace/yangyi/terminal-rl/scripts/run_swegym_getmoto343_grpo.sh
```

## 训练闭环

```text
当前模型采样多条轨迹
  -> terminal-rl 执行任务并打 reward
  -> Atropos API 收集 ScoredDataGroup
  -> trainer 计算 group 内 advantage
  -> 正 advantage 轨迹 token 概率上调
  -> 负 advantage 轨迹 token 概率下调
  -> optimizer.step 更新 LoRA
  -> 新 LoRA 同步给 rollout server
  -> 下一轮继续采样
```
