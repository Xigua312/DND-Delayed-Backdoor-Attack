from .poisoner import Poisoner
from .badnets_poisoner import BadNetsPoisoner
from .ep_poisoner import EPPoisoner
from .sos_poisoner import SOSPoisoner
from .synbkd_poisoner import SynBkdPoisoner
from .stylebkd_poisoner import StyleBkdPoisoner
from .addsent_poisoner import AddSentPoisoner
from .trojanlm_poisoner import TrojanLMPoisoner
from .neuba_poisoner import NeuBAPoisoner
from .por_poisoner import PORPoisoner
from .lwp_poisoner import LWPPoisoner
from .dnd_poisoner import DNDPoisoner
from .clattack_poisoner import CLAttackPoisoner
from .attention_poisoner import AttentionPoisoner
from .dualtrigger_poisoner import DualTriggerPoisoner
from .position_word_poisoner import PositionWordPoisoner

POISONERS = {
    "base": Poisoner,
    "badnets": BadNetsPoisoner,
    "ep": EPPoisoner,
    "sos": SOSPoisoner,
    "synbkd": SynBkdPoisoner,
    "stylebkd": StyleBkdPoisoner,
    "addsent": AddSentPoisoner,
    "trojanlm": TrojanLMPoisoner,
    "neuba": NeuBAPoisoner,
    "por": PORPoisoner,
    "lwp": LWPPoisoner,
    "dnd": DNDPoisoner,
    "clattack": CLAttackPoisoner,
    "attention": AttentionPoisoner,
    "dualtrigger": DualTriggerPoisoner,
    "position_word": PositionWordPoisoner,
}


def load_poisoner(config):
    return POISONERS[config["name"].lower()](**config)
