# simulator/env_template.py
# 这是 DeepInfra 可能返回的模拟器模板示例，实际生成器会写入 simulator_env.py
class SimulatorEnv:
    def __init__(self, params):
        self.params = params
        self.grid_w = params.get("cols", 20)
        self.grid_h = params.get("rows", 15)
        self.player = params.get("initial_player", [1,1])
        self.boxes = [list(b) for b in params.get("boxes", [])]
        self.targets = [list(t) for t in params.get("targets", [])]
    def reset(self):
        return self._get_state()
    def step(self, action):
        # implement push logic consistent with Sokoban
        # return state, reward, done, info
        pass
    def _get_state(self):
        return {"player": list(self.player), "boxes": [list(b) for b in self.boxes], "targets": [list(t) for t in self.targets]}
