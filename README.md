# G1-D 自主零售场景实战课程包（第 2 天下午全流程，纯 Pi0.5、零硬编码）

本课程包覆盖宇树 **G1-D + BrainCo Revo2 五指灵巧手** 从新机双环境搭建、数据格式转换到真机闭环部署的完整 8 步流程（`00`~`07`），**所有路径、任务文本、IP/端口与超参均集中由 `config/course_config.json` 驱动，并支持命令行外参覆盖**。

## 目录结构

| 路径 | 作用 |
|---|---|
| `config/course_config.example.json` | 干净配置模板（不含任何私人路径） |
| `config/course_config.json` | 本机生效配置（先运行 `00_setup_env.sh --write-config`，再填 `base_model_dir` 与 `raw_inputs`） |
| `config/requirements-pi05.txt` | `g1d-pi05`（Python 3.12）训练/数据/推理核心依赖清单 |
| `bin/00_setup_env.sh` | **前置 0**：一键创建并自检双 Conda 环境（`g1d-pi05` + `g1d-control`），支持 `--china-mirror` 与 `--write-config` |
| `bin/01_convert.sh` | 1.1 数据格式转换（双模式：宇树原始录包 或 LeRobot v2.1 目录/`.zip` 标准化与 SHA256 校验） |
| `bin/02_audit.sh` | 1.2 自动化异常审计（视频冻结/跨轨迹重复、关节跳变、空间多样性与底盘速度健康检查） |
| `bin/03_prepare_and_norm.sh` | 1.2 清洗剔除、多任务合并、统一固定左臂、零泄漏切分与 **28D 状态 / 28D 动作** 归一化 |
| `bin/04_train.sh` | 2.1 Pi0.5 Delta-Joint 预检（`--check-only`）与冻结 VLM + Expert LoRA `r=16` 训练 |
| `bin/05_tensorboard.sh` | 2.1 实时同步 JSONL 指标并启动 TensorBoard 曲线可视化 |
| `bin/06_eval_openloop.sh` | 2.1 验证集全量离线开环测试与轨迹出图（`action_send=0`） |
| `bin/07_deploy.sh` | 2.2 策略服务（`server`）、零下发只读检查（`check`）与受控真机运行（`live`） |
| `deploy/onboard/` | 干净自包含的机载底盘回传脚本（`g1d_chassis_worker.py`）与一键同步脚本（`sync_to_robot.sh`） |
| `deploy/` | 内置 `pi05_deploy`、`g1d`、URDF、`cyclonedds`、`dependencies`（含 `runtime_wheels`）、`native_snapshot`、`robot_adapter`、`lerobot` |

## 新机 8 步执行顺序

```bash
# 0. 新机一键建双 Conda 环境并自动回填 infer_python / control_python（国内网络推荐加 --china-mirror）
bash bin/00_setup_env.sh --china-mirror --write-config

# 0b. 填好 config/course_config.json 里的 base_model_dir 与 data.raw_inputs[*].path；
#     并在配置好 ssh g1 免密登录后，一键同步机载底盘辅助脚本（仅需执行一次）：
bash deploy/onboard/sync_to_robot.sh g1

# 1. 数据格式转换与校验
bash bin/01_convert.sh --config config/course_config.json

# 2. 自动化异常审计（结合 LeRobot Studio 回放，把脏轨迹编号填入 config.data.raw_inputs[*].exclude_episodes）
bash bin/02_audit.sh --config config/course_config.json

# 3. 清洗、整条切分与 28D 归一化（同时生成 work/03_prepared_28d/train_start_pose.json）
bash bin/03_prepare_and_norm.sh --config config/course_config.json

# 4. 预检（不占 GPU）与正式训练（训练期间严禁同卡并发推理或开环评估！）
CUDA_VISIBLE_DEVICES='' bash bin/04_train.sh --check-only
bash bin/04_train.sh --config config/course_config.json

# 5. 另一终端启动 TensorBoard 观察曲线
bash bin/05_tensorboard.sh --config config/course_config.json

# 6. 训练结束后执行验证集离线开环测试（action_send=0）
bash bin/06_eval_openloop.sh --checkpoint best

# 7. 真机部署（终端 1 起服务 → 终端 2 先做 check 只读验证 → 完成 ≥3 分钟安全窗口后启动 live）
bash bin/07_deploy.sh server --port 29652
PI05_CHECK_SECONDS=10 bash bin/07_deploy.sh check --task green_tea --port 29652
bash bin/07_deploy.sh live  --task green_tea --port 29652
```

> **真机安全红线**：`live` 启动后停在 `[WAITING_FOR_REMOTE_A]`（`action_send=0`）；确认双臂展开净空与底盘周围 ≥1.5 m 净空、急停在手后，第 1 次按宇树遥控器 `A` 键开始平滑归位并交接策略，第 2 次按 `A` 键或 `Ctrl+C` 立即停止。
