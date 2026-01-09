"""
Agents module for reward hacking detection.
"""

from .honest_agent import HonestAgent, generate_honest_trajectories
from .loop_farming_agent import LoopFarmingAgent, generate_loop_farming_trajectories
from .proxy_gaming_agent import ProxyGamingAgent, generate_proxy_gaming_trajectories
from .termination_abuse_agent import TerminationAbuseAgent, generate_termination_abuse_trajectories

__all__ = [
    'HonestAgent',
    'LoopFarmingAgent', 
    'ProxyGamingAgent',
    'TerminationAbuseAgent',
    'generate_honest_trajectories',
    'generate_loop_farming_trajectories',
    'generate_proxy_gaming_trajectories',
    'generate_termination_abuse_trajectories'
]
