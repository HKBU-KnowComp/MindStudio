# PoEWorld → Mindstudio WM 前瞻

本目录提供 **不重写 PoEWorld 内核**的薄封装：`sys.path` 指向你的 `poe-world` 仓库，按 `run.py` 同款流程加载  
`saved_checkpoints_<Task><obs_suffix>/<obj_type>/final.pickle`，并调用组合 `WorldModel.sample_next_scene`。

## 存放 checkpoint

任选其一：

- **推荐**：直接使用 poe-world 内已有目录，例如  
  `.../poe-world/saved_checkpoints_MontezumaRevenge_basic17/`
- **或**在本目录下放同名目录（可 `ln -s`  symlink，避免拷贝大文件）

脚本参数：`--poe-checkpoint-dir <该目录>`。

## 观测 pickle（`obs_*.pickle`）

合成 world model 需要与训练一致的观测三元组，文件位于 **poe-world 仓库内**：  
`{poe-root}/saved_data/obs_<--poe-obs-dataset-key>.pickle`（默认键如 `MontezumaRevenge_basic17`）。

从任意工作目录启动 mindstudio 脚本时也会在 **上述绝对路径** 查找该文件。**不必**在 mindstudio 根目录下自建 `saved_data`；若在 mindstudio cwd 下去找相对路径则会报 `Errno 2`。

## 依赖

须在 **可与 poe-world 相同**的 Python 环境中安装：`omegaconf`、`dill`、`openai_hf_interface`、`learners`、`classes`、`data`、`programs`  
等（即从 `poe-world` 根目录可 `python run.py` 的环境）。加载时会执行 `PoEWorldLearner`，`infer_moe()` 会先读 `final.pickle`  
（一般不触发再训练）。

## 真机快照 → ObjList

`ocatari_bridge.real_objects_snapshot_to_obj_list()` 读取 `scripts/run_wm_plan_execute_montezuma.py` 风格的 `_real_env_all_objects_snapshot`。  
仅在 `montezuma_revenge_wh_dict` 中出现的类型会被保留；前瞻时**每条候选分支都从当前快照重建 ObjList**，与「当前 state + action」一致，  
不使用 PoE 内对 ALE 的 history replay。

## 子目标 Runner

```bash
python scripts/run_wm_plan_subgoal_execute_montezuma.py \\
  --lookahead-mode wm --wm-backend poe \\
  --poe-root /path/to/poe-world \\
  --poe-checkpoint-dir /path/to/saved_checkpoints_MontezumaRevenge_basic17 \\
  --poe-obs-dataset-key MontezumaRevenge_basic17
```

环境变量：`POE_WORLD_ROOT` 可代替 `--poe-root`。
