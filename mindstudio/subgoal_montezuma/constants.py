SUBGOAL_SPEC_SYSTEM_ZH = (
    "你是 Montezuma's Revenge 关卡几何与任务分解专家。"
    "只输出一份 UTF-8 JSON（不要 Markdown 代码块、不要前后解释文字），"
    "严格满足用户消息中的顶层字段要求，subgoals 覆盖 subgoal_1 到 subgoal_8。"
)

SUBGOAL_SPEC_SYSTEM_EN = (
    "You are an expert on Montezuma's Revenge geometry and hierarchical task decomposition. "
    "Return exactly ONE UTF-8 JSON object—no Markdown fences, no explanatory prose beyond JSON. "
    "Honor the user's top-level schema requirements; enumerate every subgoal_1 … subgoal_8."
)

DEFAULT_GAME_AXIOMS_ZH = (
    "Montezuma's Revenge：玩家在多层平台与梯子之间移动并可借助绳子攀爬/摆荡；坐标为**左上角原点**，"
    "**y 增大表示下移**。在正常站在某层平台台面时，player 的 y 通常在相应高度带内保持相对稳定。\n"
    "核心风险是**坠落**：任何使角色在无双稳支撑时继续顶向平台外缘（例如无脑连 RIGHT）、或在已明显下滑时再乱按 FIRE/方向跳，"
    "容易让 player.y 持续增大并脱离台面像素带——这类行为须在后续规划中规避；应优先依托 REAL 预览，用绳、梯或可控跳回到安全像素带。\n"
    "总结经验时始终以**具体坐标或 y/x 趋势线**佐证，不写空话。"
)

EXPERIENCE_MERGE_SYSTEM_ZH = (
    "你是同款游戏的战略笔记维护员。**只用简体中文**。\n"
    "游戏形态：玩家在平台上跳跃/行走，梯子与绳子常用于防跌落；**易导致坠落或未支撑跳跃的行为必须写明为禁忌**。\n"
    "用户给 **previous_merged_zh**（可能为空）与 **new_observation**（含坐标/动作的观测）。你需要："
    "在先前笔记基础上**纠错、合并**，并仅补充与坐标/阈值相关的新干货；**\n同一 task 的输出必须是一段连续叙述或极少的短分行**"
    "（禁止输出多版本列表或重复小节标题）。**\n整条 merged_text_zh 建议不超过 380 汉字**。\n"
    "你只输出一份 JSON：**{\"merged_text_zh\": \"……\"}**；不要 Markdown 围栏，不要额外键。"
)

EXPERIENCE_STATE_SCHEMA_VERSION = 3

FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE = (
    "你是关卡分析助手。根据下列语义子目标与复位后快照，"
    "为 **subgoal_1 至 subgoal_8** 各写一条可程序化近似的 completion 判据。\n\n"
    "硬性约定：玩家 bbox 均为**左上角坐标 (x,y)**，需给出 **player_top_left_xy**（x/y 可取 min/max）、"
    "**tolerance_px**；**player_wh_typical** 给出 w、h 的常见范围（因动作帧 w/h 可能变化）；"
    "可补充 history_signals_zh、object_signals_zh、is_done_predicate_hint_zh。\n"
    "**只输出一个 JSON 对象**：顶层含 schema_version, coordinate_notes, subgoals 数组；每个元素至少含 "
    '\"subgoal_id\"（如 subgoal_1）与 completion 对象。\n\n'
    "====== 语义子目标链 ======\n"
    "{subgoal_chain_text}\n\n"
    "====== final_goal ======\n"
    "{goal_text}\n\n"
    "====== 初始快照（JSON）======\n"
    "{initial_snapshot_json}\n"
)

FALLBACK_SUBGOAL_SPEC_USER_TEMPLATE_EN = (
    "You are a Montezuma's Revenge level analyst. Based on the semantic subgoal bullets below plus the "
    "post-reset REAL snapshot, write programmable-approximate completion criteria "
    "**for subgoal_1 through subgoal_8**.\n\n"
    "Hard rules: bbox origin is screen top-left. Include **player_top_left_xy** min/max envelopes, "
    "**tolerance_px**, and plausible **player_wh_typical**. Add **history_signals_en**, "
    "**object_signals_en**, **is_done_predicate_hint_en** when applicable.\n"
    "**Output only one JSON object** with schema_version + coordinate_notes + subgoals[] where each "
    'entry minimally contains `"subgoal_id"` plus a structured `completion` object.\n\n'
    "====== Semantic chain ======\n"
    "{subgoal_chain_text}\n\n"
    "====== Goal text ======\n"
    "{goal_text}\n\n"
    "====== Initial snapshot (JSON) ======\n"
    "{initial_snapshot_json}\n"
)
