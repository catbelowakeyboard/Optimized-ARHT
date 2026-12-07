"""OARHT: the interactive storm simulator and synthetic radar viewer.

The established implementation namespace remains shared so legacy imports and
saved integrations use the same backend and process state.
"""
from arhtmodelviewer import PROJECT, USER_HOME, __version__

__all__ = ['PROJECT', 'USER_HOME', '__version__']
