from .defender import Defender
from .strip_defender import STRIPDefender
from .rap_defender import RAPDefender
from .onion_defender import ONIONDefender
from .bki_defender import BKIDefender
from .cube_defender import CUBEDefender
from .nete_defender import NETEDefender
from .clibe_defender import CLIBEDefender
from .xgraad_defender import XGRAADDefender

DEFENDERS = {
    "base": Defender,
    'strip': STRIPDefender,
    'rap': RAPDefender,
    'onion': ONIONDefender,
    'bki':  BKIDefender,
    'cube': CUBEDefender,
    'nete': NETEDefender,
    'clibe': CLIBEDefender,
    'xgraad': XGRAADDefender,
}

def load_defender(config):
    return DEFENDERS[config["name"].lower()](**config)
