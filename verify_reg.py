import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from games.registry import available_games
print('registered:', sorted(available_games().keys()))
from mindstudio.agent.game_specs import get_game_spec
for g in ['alien', 'assault', 'skiing']:
    s = get_game_spec(g)
    print(g, s.tracked_types, s.data_source_choices)
