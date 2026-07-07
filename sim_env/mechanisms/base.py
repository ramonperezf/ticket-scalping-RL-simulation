"""
Shared interface that every allocation mechanism implements.

A mechanism receives a single, uniform stream of buy requests each
tick - it cannot tell a genuine fan's request from an adversarial
one. All it sees is: who is asking (an identity), what tier they
want (or None, if they haven't decided/declared one yet), and how
many units they want.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class BuyRequest:
    identity: str
    tier: Optional[str]
    quantity: int


@dataclass
class BuyResult:
    identity: str
    tier: str
    granted: int


class AllocationMechanism(ABC):

    @abstractmethod
    def allocate(self, requests, inventory, tick):
        pass

    def start_new_round(self):
        pass

    def will_admit_next(self, identity):
        return True