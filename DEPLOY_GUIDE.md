# G1-D 自主零售全流程实操部署文档（数采后一键照做版）

> **适用分支**：`rky_fix`
> **适用前提**：本仓库已解压放置在 `~/ws/G1D_Retail_Course_Pack` 目录下。
> **文档目标**：每一条命令都可以直接复制粘贴执行，覆盖从 **双环境搭建 → 数据转换 → 质量审计 → 清洗与 28D 归一化 → Pi0.5 微调训练 & TensorBoard → 离线开环评估 → 真机含底盘闭环部署与多任务切换** 的完整 7 个环节。

---

## 开始前确认（3 样东西准备好）

1. **硬件与系统**：Ubuntu Linux + NVIDIA 显卡（推荐显存 ≥ 24 GB，如 RTX 4090 / 4090 D / 5090；驱动支持 CUDA 12.x），已安装 Miniconda（位于本机 ext4 硬盘，**不要装在外置 USB 移动硬盘上**）。
2. **Pi0.5 基座模型目录**：本机已有下载好的 Pi0.5 基座模型文件夹（例如 `pi05_base_openpi_bf16_lerobot`，里面应包含权重和 `tokenizer/` 目录）。
3. **数采导出的数据**：支持宇树采训推平台导出的**任意一种格式**（目录或 `.zip` 均可，脚本会自动识别）：
   - **原始录包**（包含 `episode_XXXX/data.json` + `colors/`）
   - **LeRobot v2.1**（包含 `meta/info.json` + `data/` + `videos/`）

每次打开新终端，先进入仓库目录：

```bash
cd ~/ws/G1D_Retail_Course_Pack
```

---

## 环节 1：新机双环境一键搭建与自检（`00_setup_env.sh`）

这一步会自动创建并校验两个互相隔离的 Conda 环境，并把两个 Python 路径自动写进 `config/course_config.json`：
- `g1d-pi05`（Python 3.12）：负责数据转换、审计、归一化、Pi0.5 训练、TensorBoard、离线评估与 GPU 策略服务；
- `g1d-control`（Python 3.10）：负责真机 250 Hz 底层控制（CycloneDDS + Pinocchio + OSQP + ZMQ）。

### 1.1 一键安装并自动回填配置

```bash
cd ~/ws/G1D_Retail_Course_Pack
PIP_CONFIG_FILE=/dev/null bash bin/00_setup_env.sh --china-mirror --write-config
```

> 说明：加 `PIP_CONFIG_FILE=/dev/null` 可以避免本机旧的 `~/.config/pip/pip.conf`（例如失效的 NGC 源）拖慢或卡住安装；国内网络推荐保留 `--china-mirror`。如果机器是海外直连网络，可以去掉 `--china-mirror`。

### 1.2 仅做环境自检（已装好环境时快速复查）

如果当前机器已经搭建好环境，想确认双环境正常且配置已回填，只需跑这一条：

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/00_setup_env.sh --check-only --write-config
```

**成功标志**：终端依次打印以下两行，且没有报错：
- `PI05_ENV_OK: torch= ... transformers= ... peft= ...`
- `CONTROL_ENV_OK: pinocchio= 3.1.0 zmq= ... osqp= ...`

---

## 环节 1.5：填写核心配置文件（`config/course_config.json`）

全流程的所有路径、任务提示词、训练超参、机器人 IP/端口都集中在 `config/course_config.json`。**只需要改 2 处必填项**（真机部署前再核对第 3 处）：

打开配置文件编辑（可用 `nano`、`vim` 或 VS Code）：

```bash
cd ~/ws/G1D_Retail_Course_Pack
nano config/course_config.json
```

重点检查和修改以下字段：

```jsonc
{
  "paths": {
    "work_root": "./work",
    // 【必填 1】改为你本机 Pi0.5 基座模型的绝对路径
    "base_model_dir": "/绝对路径/pi05_base_openpi_bf16_lerobot",
    // 以下两项已由 00_setup_env.sh --write-config 自动填好，无需手改
    "infer_python": "/home/<用户名>/miniconda3/envs/g1d-pi05/bin/python",
    "control_python": "/home/<用户名>/miniconda3/envs/g1d-control/bin/python"
  },
  "data": {
    "fps": 30,
    // 【必填 2】填入你采集的 1 个或多个任务的数据路径（目录或 .zip 都行）
    "raw_inputs": [
      {
        "name": "task_green_tea",
        "path": "/绝对路径/你的绿茶数据目录或zip",
        "task_prompt": "pick up green tea",
        "exclude_episodes": []
      },
      {
        "name": "task_cola_return",
        "path": "/绝对路径/你的可乐返回数据目录或zip",
        "task_prompt": "pick up cola and return",
        "exclude_episodes": []
      }
    ]
  },
  "deploy": {
    // 【真机部署前核对 3】机器人网口 IP 与 SSH 别名
    "network_interface": "auto",
    "robot_image_host": "192.168.123.164",
    "robot_ssh_host": "g1",
    "default_task": "green_tea",
    // 注意：这里的 prompt 必须和上面 data.raw_inputs 里的 task_prompt 一字不差！
    "tasks": {
      "green_tea": {
        "prompt": "pick up green tea",
        "lock_chassis": false
      },
      "cola_return": {
        "prompt": "pick up cola and return",
        "lock_chassis": false
      }
    }
  }
}
```

> **提示**：如果你目前只有 **1 个任务**，直接删掉 `raw_inputs` 里的第二个花括号块即可；`exclude_episodes` 先保持 `[]`，等环节 3 审计完再填要剔除的脏轨迹编号。

改完后运行下面这条命令，检查 JSON 语法有没有写错（比如多写了逗号）：

```bash
python3 -m json.tool config/course_config.json > /dev/null && echo "course_config.json 语法正确！"
```

---

## 环节 2：双格式数据转换与标准化（`01_convert.sh`）

这一步会把 `config/course_config.json` 中 `raw_inputs` 里的所有数据（无论原始录包还是 LeRobot v2.1，目录还是 `.zip`）统一转成规范 **77D 状态 / 44D 动作** 的 LeRobot v2.1 格式，并生成 `data.sha256` 校验清单。

### 2.1 按配置文件批量转换全部任务

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/01_convert.sh --config config/course_config.json
```

### 2.2 （可选）临时单独转换某一个目录或 `.zip`

```bash
bash bin/01_convert.sh \
  --input /绝对路径/某任务数据.zip \
  --output work/01_lerobot_base/task_green_tea \
  --task-prompt "pick up green tea" \
  --fps 30
```

### 2.3 检查转换产物

```bash
ls -lh work/01_lerobot_base/
```

**成功标志**：每个任务目录下都有 `data/`、`videos/`、`meta/info.json`、`meta/conversion_manifest.json` 和 `data.sha256`。

---

## 环节 3：自动化数据质量审计（`02_audit.sh`）

这一步会自动扫描所有转换好的数据集，检查：
- 损坏 / 0 字节文件、`NaN`/`Inf` 脏数值
- 跨轨迹重复视频（`duplicate_videos`）、视频卡帧冻结（`frozen_videos`）
- 右臂单帧关节跳变（>0.35 rad）
- 抓握姿态空间多样性（`narrow_warning`）
- 底盘实测速度与下发速度相关性（`state_action_vx_corr`）

### 3.1 运行全量审计

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/02_audit.sh --config config/course_config.json
```

> 如果数据量很大、想先快速跳过视频解码查卡帧，可临时加 `--no-freeze-check`；正式训练前建议跑完整检查。

### 3.2 查看审计报告并登记脏轨迹

审计报告保存在 `work/02_audit_report/audit_<任务名>.json`，可以直接查看摘要：

```bash
ls -lh work/02_audit_report/
cat work/02_audit_report/audit_*.json
```

重点看 4 个指标：
1. **`anomaly_count`**：为 `0` 最好；若大于 `0`，把 `anomalies` 里涉及的 `ep` 编号（尤其是 `frozen_video_stream`、`duplicate_video_across_episodes`、`non_finite_state_or_action`、`large_joint_jump`）记下来。
2. **`grasp_spatial_diversity.narrow_warning`**：如果为 `true`，说明采集时目标物体摆放位置变化偏窄（不阻断流程，但建议后续补采多位置数据提升泛化）。
3. **`chassis_state_health.state_action_vx_corr`**：正常含底盘移动的数采应为明显正相关（如 `> 0.5`）；如果几乎为 0，说明采数据时底盘回传异常或全程未移动。
4. **登记剔除编号**：打开 `config/course_config.json`，把要剔除的坏轨迹编号填进对应任务的 `exclude_episodes`（例如 `[3, 17]`），没有坏轨迹就保持 `[]`。

---

## 环节 4：数据清洗、多任务合并与 28D 归一化（`03_prepare_and_norm.sh`）

这一步会自动完成：
1. 按 `exclude_episodes` 剔除脏轨迹；
2. 合并多个任务（如绿茶 + 可乐返回），并统一固定左臂姿态基准；
3. **按整条轨迹零泄漏切分** `train` / `val`（每个任务哪怕只有 2 条小样本也能切出 1 条验证集用于冒烟；正式训练建议每个任务 ≥ 20 条）；
4. **仅用训练集**计算 28D 状态 / 28D Delta-Joint 动作的 `norm_stats.json`，并自动同步到训练目录；
5. 生成真机平滑归位所需的初始姿态文件 `work/03_prepared_28d/train_start_pose.json`。

### 4.1 一键清洗、切分并生成归一化统计

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/03_prepare_and_norm.sh --config config/course_config.json
```

### 4.2 核对输出摘要

```bash
cat work/03_prepared_28d/prepare_summary.json
ls -lh work/03_prepared_28d/
```

**成功标志**：能看到 `train_episodes`、`val_episodes`、`state_dim: 28`、`action_dim: 28`，并且目录下生成了：
- `work/03_prepared_28d/train/` 和 `work/03_prepared_28d/val/`
- `work/03_prepared_28d/norm_stats.json` 和 `work/03_prepared_28d/train_start_pose.json`
- `work/04_train_exports28d/norm_stats.json`（已自动同步过去）

---

## 环节 5：Pi0.5 模型预检、微调训练与 TensorBoard 监控（`04_train.sh`、`05_tensorboard.sh`）

> **显存安全铁律**：单卡训练期间，**严禁**在同一张 GPU 上并发跑推理服务（`07_deploy.sh server`）或离线评估（`06_eval_openloop.sh`），否则极易显存爆掉（OOM）导致训练中断！

### 5.1 CPU 预检（不占 GPU，约 1~2 分钟，强烈建议必跑）

验证 28D 归一化往返精度、14D 相对关节增量掩码和 LoRA 注入结构是否正确：

```bash
cd ~/ws/G1D_Retail_Course_Pack
CUDA_VISIBLE_DEVICES='' bash bin/04_train.sh --check-only
```

看到预检通过正常退出（退出码 0），就可以上 GPU 开训了。

### 5.2 （可选）先跑 20 步极速冒烟，确认显存和流程 100% 通畅

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/04_train.sh --config config/course_config.json --steps 20 --eval-every 20 --save-every 20
```

> 如果 20 步冒烟正常结束，正式训练前可以先删掉临时权重再从头跑：
> `rm -rf work/04_train_exports28d/checkpoints work/04_train_exports28d/best_weights work/04_train_exports28d/best.json work/04_train_exports28d/*metrics.jsonl`

### 5.3 启动正式单卡 GPU 微调训练

默认配置为：冻结 VLM + Action Expert LoRA（`r=16`）、`steps=15300`、`batch_size=8`、每 `1000` 步自动做验证集评估并更新 `best.json` / `checkpoints/latest.json`。

**方式 A：前台直接跑（适合本地桌面或已经在 `tmux` 里）**

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/04_train.sh --config config/course_config.json --skip-cpu-lora-audit
```

**方式 B：后台防断线跑（推荐远程 SSH 使用）**

```bash
cd ~/ws/G1D_Retail_Course_Pack
nohup bash bin/04_train.sh --config config/course_config.json > work/train.log 2>&1 &
tail -f work/train.log
```

> 看日志时按 `Ctrl+C` 仅退出 `tail`，不会停止后台训练。

### 5.4 （可选）断点续训

如果中途中断，想从某个已保存的 checkpoint（例如 `005000`）继续训练：

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/04_train.sh --config config/course_config.json \
  --resume-from work/04_train_exports28d/checkpoints/005000
```

### 5.5 另开一个终端启动 TensorBoard 实时看曲线（`05_tensorboard.sh`）

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/05_tensorboard.sh --config config/course_config.json
```

- **本机浏览器**：直接打开 `http://127.0.0.1:6007`
- **远程训练机**：在你的本地电脑终端执行 SSH 端口转发，再打开本机浏览器 `http://127.0.0.1:6007`：
  ```bash
  ssh -L 6007:127.0.0.1:6007 <用户名>@<训练机IP>
  ```

重点盯住 3 条曲线：
- `train/loss`：应平稳下降
- `eval/test_loss`：同步下降并在后期趋稳
- `eval/right_arm_dq_mae_rad`：右臂增量预测误差（越低越好；系统会自动把最优步数记录到 `work/04_train_exports28d/best.json`）

### 5.6 （可选）跨机部署：把训好的权重拷到部署机

如果你在**训练机**训练、在另一台**工控机/部署机**上连真机：
1. 把训练机上的 `work/04_train_exports28d/` 整个目录（至少含 `norm_stats.json`、`norm_metadata.json`、`best.json`、`best_weights/` 或 `checkpoints/`）拷贝到部署机的 `~/ws/G1D_Retail_Course_Pack/work/04_train_exports28d/`；
2. 把 `work/03_prepared_28d/train_start_pose.json` 拷贝到部署机的 `~/ws/G1D_Retail_Course_Pack/work/03_prepared_28d/train_start_pose.json`；
3. 本分支已支持跨机相对路径自动解析 `best.json`/`latest.json`，拷贝过去后直接可用，无需手工修改 JSON 里的绝对路径！

---

## 环节 6：离线开环评估与轨迹出图（`06_eval_openloop.sh`）

**先确认训练已经结束**（可用 `nvidia-smi` 看显存已释放），然后跑全量验证集离线开环测试（全程 `action_send=0`，无需连机器人）：

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/06_eval_openloop.sh --checkpoint best
```

> 也可以把 `--checkpoint best` 换成 `--checkpoint latest` 或具体权重目录路径。

### 查看评估报告与对比图

```bash
cat work/05_openloop_eval/openloop_eval_report.json
ls -lh work/05_openloop_eval/*.png
```

上真机前的验收要点：
1. `non_finite_params` 和 `non_finite_outputs` 必须全部为 **`0`**；
2. `latency_ms.p95`：单次动作块推理延迟应在实时要求内（RTX 4090 / 4090 D 通常在 ~50–120 ms，远小于 10 步 = 333 ms 的执行周期）；
3. `aggregate` 中重点看 `r_arm_dq_mae_rad`（越小越好）、`r_arm_dir_acc_gt002`（方向准确率越高越好，建议 > 0.8）、`r_ee_mae`（灵巧手误差）、`chassis_vx_corr`（底盘速度相关性）；
4. 打开 `work/05_openloop_eval/openloop_task*.png`，肉眼确认预测虚线（`Pred`）紧跟真值实线（`GT`），右臂、灵巧手和底盘 `vx`/`wz` 的起停节奏一致、没有剧烈抖动或飘飞。

---

## 环节 7：真机含底盘闭环部署与多任务推理展示（`sync_to_robot.sh` + `07_deploy.sh`）

> ⚠️ **真机安全红线（每次开机上电必读）**
> 1. 确认机器人已稳定就位，双臂展开净空，**底盘四周留出至少 1.5 米无障碍净空**；
> 2. 宇树遥控器拿在操作员手里；
> 3. `live` 启动后会停在 `[WAITING_FOR_REMOTE_A]`（`action_send=0`，不会动）；
> 4. 确认安全后 **第 1 次按遥控器 `A` 键**：机械臂先低速平滑归位到训练初始姿态（归位期间底盘锁死为 0），随后自动切入模型闭环控制；
> 5. 执行中遇到任何异常，**第 2 次按遥控器 `A` 键** 或在终端按 **`Ctrl+C`** 立即停止！

### 7.1 配置本机到机器人 PC2 的 SSH 免密登录（首次部署做一次）

先确认本机能 `ping` 通机器人（默认 `192.168.123.164`）：

```bash
ping -c 3 192.168.123.164
```

检查是否已配好 `Host g1` 免密登录：

```bash
ssh -o BatchMode=yes -o ConnectTimeout=5 g1 hostname
```

如果上面命令报错（还没配过 `g1` 别名或免密），按下面 3 条命令一次性配好：

```bash
# 1) 如果本机还没有 SSH 密钥就生成一把（已有可直接跳过）
[ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519

# 2) 往 ~/.ssh/config 追加 g1 别名（如已有其他别名也可在 course_config.json 里改 robot_ssh_host）
grep -q "^Host g1$" ~/.ssh/config 2>/dev/null || cat <<'EOF' >> ~/.ssh/config

Host g1
  HostName 192.168.123.164
  User unitree
EOF

# 3) 复制公钥到机器人（按提示输入一次 unitree 密码，默认常为 123）
ssh-copy-id g1

# 4) 验证无密码直连成功
ssh -o BatchMode=yes -o ConnectTimeout=5 g1 hostname
```

### 7.2 一键同步机载底盘控制脚本并检查机载服务（首次部署做一次）

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash deploy/onboard/sync_to_robot.sh g1
```

**检查输出**：
- `g1d_chassis_worker.py` 成功同步到 `/home/unitree/g1d_pi05_onboard/g1d_chassis_worker.py`；
- `brainco_hand.service` 和 `teleimager.service` 状态均为 `active`；
- 能看到 `slamware_ros_sdk_server_node` 正在运行（如果没跑，先在机器人端拉起底盘服务）。

### 7.3 核对部署配置与离线资源预检（零下发）

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/07_deploy.sh print-config
bash bin/07_deploy.sh preflight
```

**检查要点**：
- `print-config` 里的 `PI05_NETWORK_INTERFACE` 应自动指向与 `192.168.123.164` 同网段的有线网口（例如 `enp4s0` / `eno1`）；如果识别错了，用 `ip -4 addr` 查真实网口名，填到 `config/course_config.json` 的 `deploy.network_interface`。
- `preflight` 返回的 JSON 中必须有：
  - `"resources_ok": true`
  - `"inference_imports_ok": true`
  - `"control_probe_ok": true`
  - `"problems": []`

### 7.4 【终端 1】启动本地 GPU 策略服务（`server`）

开一个专门的终端窗口（**终端 1**），启动后一直保持运行：

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/07_deploy.sh server --port 29652
```

> 如果提示端口 `29652` 被旧服务占用，直接加 `--replace-server` 覆盖重启：
> ```bash
> bash bin/07_deploy.sh server --port 29652 --replace-server
> ```

**就绪标志**：终端 1 打印出 `PI05-G1D-V21 READY host=127.0.0.1 port=29652 ...`。
**多任务切换技巧**：终端 1 的 `server` 启动一次即可，后续在终端 2 切换不同任务（`--task green_tea` ↔ `--task cola_return`）**完全不需要重启 `server`**！

### 7.5 【终端 2】真机零下发只读联调（`check`，`action_send=0`，上真机前必做！）

另开一个终端窗口（**终端 2**），连真机读 10 秒真实图像与 28D 状态并跑模型推理，全程**不会向电机或底盘发任何指令**：

```bash
cd ~/ws/G1D_Retail_Course_Pack
PI05_CHECK_SECONDS=10 bash bin/07_deploy.sh check --task green_tea --port 29652
```

**通过标志**：
- 10 秒后正常退出（退出码 0），无报错、无明显 OOD 告警；
- 终端输出中的录制路径在 `work/06_deploy_runtime/check_<时间戳>/`，且其中的 `result.json` 显示 `writes: 0`、`errors: []`、`queries > 0`。

### 7.6 【终端 2】受控真机闭环执行（`live`）

#### 第一步（强烈推荐）：先锁底盘，原地单测机械臂与灵巧手

确认模型控臂和抓握动作平滑、方向正确，再解锁底盘：

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/07_deploy.sh live --task green_tea --lock-chassis --port 29652
```

1. 等待终端打印 `[WAITING_FOR_REMOTE_A] 真机已就绪，当前未发送任何动作指令 (action_send=0)`；
2. 再次确认周围净空，按 **第 1 次遥控器 `A` 键**，机械臂低速平滑归位后自动开始执行；
3. 观察正常后，按 **第 2 次遥控器 `A` 键** 或 `Ctrl+C` 停止。

#### 第二步：解锁底盘，跑完整移动抓取与多任务切换展示

**任务 1：移动抓绿茶（`green_tea`，默认解锁底盘）**

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/07_deploy.sh live --task green_tea --port 29652
```

执行结束按 `A` 键停止后，**保持终端 1 的 `server` 不动**，在终端 2 直接启动任务 2：

**任务 2：抓可乐并返回（`cola_return`，默认解锁底盘）**

```bash
cd ~/ws/G1D_Retail_Course_Pack
bash bin/07_deploy.sh live --task cola_return --port 29652
```

> **临时切换自定义语言指令**（不改配置文件直接跑）：
> ```bash
> bash bin/07_deploy.sh live --prompt "pick up green tea" --port 29652
> ```

每次 `check` / `live` 的完整状态日志、模型查询记录与回放数据都会自动归档到 `work/06_deploy_runtime/` 下对应时间戳目录，方便复盘排障。

---

## 常见问题速查（Troubleshooting）

| 报错现象 | 原因 | 解决方法 |
|---|---|---|
| `04_train.sh` 在 `LORA_AUDIT` 后长期卡住、TensorBoard 一直无数据 | CUDA / PyAV / PyArrow 初始化后 DataLoader 默认 `fork` 触发子进程锁死，且 FFmpeg 多线程争抢 CPU | 仓库已在 `scripts/train_pi05_delta_joint.py` 切换 `spawn` 启动方式并在 `deploy/third_party/lerobot/src/lerobot/datasets/video_utils.py` 设置 `stream.thread_count = 1`；若同步到新机务必保留这两处补丁 |
| `04_train.sh` 报 `AttributeError: module 'torchvision.io' has no attribute 'VideoReader'` | `torchvision >= 0.25` 移除了 `torchvision.io.VideoReader` | 仓库已在 `deploy/third_party/lerobot/src/lerobot/datasets/video_utils.py` 中兼容原生 `PyAV (av.open)` 解码；新机若遇到同类问题，同步该补丁或降级 `torchvision<0.25` 即可 |
| `g1d-pi05` 自检报 `groot_n1.py` `TypeError: non-default argument 'backbone_cfg' follows default argument` | `pip` 默认拉取了新版 `transformers >= 5.14`（将 `PreTrainedConfig` 改为 `@dataclass`），与内置 LeRobot 冲突 | 降级 `transformers` 到 `5.3.0` 并卸载冲突的 `kernels`：`conda run -n g1d-pi05 pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "transformers==5.3.0" && conda run -n g1d-pi05 pip uninstall -y kernels`，再跑 `bash bin/00_setup_env.sh --check-only --write-config` |
| `00_setup_env.sh` 报 `Permission denied: .../miniconda3/pkgs/*.conda.partial` | 之前曾用 `sudo conda` 留下 root 权限空缓存文件 | 删除残留 `.partial` 文件后重跑：`find ~/miniconda3/pkgs -maxdepth 1 -name '*.partial' ! -user "$USER" -delete` |
| `pip install` 反复提示 `pypi.ngc.nvidia.com` SSL 错误、卡很久 | `~/.config/pip/pip.conf` 残留了失效的 NGC extra-index | 安装命令前加 `PIP_CONFIG_FILE=/dev/null` |
| `g1d-control` 自检报 `~/.local/lib/python3.10/.../pinocchio ... undefined symbol` | 本机 `~/.local/lib/python3.10/site-packages` 装过旧版 pip/cmeel 版 `pinocchio` 污染了 Conda | 在 `~/miniconda3/envs/g1d-control/lib/python3.10/site.py` 中把 `ENABLE_USER_SITE = None` 改为 `ENABLE_USER_SITE = False`，再重跑 `PIP_CONFIG_FILE=/dev/null bash bin/00_setup_env.sh --only control --china-mirror` |
| `07_deploy.sh server` 报端口 `29652` 已被占用 | 上次推理服务没关干净 | 加 `--replace-server` 或换 `--port 29653` |
| `check`/`live` 报 `Mobile worker did not become ready` | SSH 免密不通，或机器人端底盘/conda 服务未起 | 1) 先验证 `ssh -o BatchMode=yes g1 hostname`；2) 重跑 `bash deploy/onboard/sync_to_robot.sh g1` 检查 `slamware_ros_sdk_server_node` 是否存活 |
| `check`/`live` 收不到相机或 DDS 状态 | 网卡名未选对（如选成了 Wi-Fi 或另一张网口） | 执行 `ip -4 addr` 找到 `192.168.123.x` 对应网卡名，填入 `config/course_config.json` 的 `deploy.network_interface` |
| `live` 报 `homing initial joint delta ... exceeds safe limit` | 真机当前双臂姿态离训练起始姿态差太远（>1.8 rad） | 断使能或用遥控器/手动把机械臂摆近默认起始姿态，再重新跑 `live` |
| 24 GB 显存 GPU 训练时 OOM | 默认 `batch_size=8` 偏大 | 把 `config/course_config.json` 的 `train.batch_size` 改为 `4`、`train.grad_accum` 改为 `2`（等效 batch 不变），或把 `gradient_checkpointing` 设为 `true` |
