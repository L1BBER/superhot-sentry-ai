from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .local_scene_graph import LocalSceneGraph
from .models import ActionPlan, WorldState


_SAFE = re.compile(r"^[0-9]{2}[A-Z]{3,12}$")


def _bucket(level_id: str) -> str:
    value = str(level_id or "").upper().strip()
    return value if _SAFE.fullmatch(value) else "UNIDENTIFIED"


class LevelRouteMemory:
    """Own one topological route graph per identified SUPERHOT level."""

    def __init__(self, config) -> None:
        self.config = config
        self.base_dir = Path(config.strategy.level_route_directory)
        self.max_loaded = max(1, int(config.strategy.level_route_max_loaded_levels))
        self.graphs: OrderedDict[str, LocalSceneGraph] = OrderedDict()
        self.current_level_id = "UNIDENTIFIED"
        self.current_confidence = 0.0
        self.current = self._graph(self.current_level_id)

    def _path(self, level_id: str) -> Path:
        return self.base_dir / f"{_bucket(level_id)}.json"

    def _graph(self, level_id: str) -> LocalSceneGraph:
        key = _bucket(level_id)
        graph = self.graphs.get(key)
        if graph is not None:
            self.graphs.move_to_end(key)
            return graph
        graph = LocalSceneGraph(
            self._path(key),
            max_nodes=self.config.strategy.local_scene_graph_max_nodes,
            match_threshold=self.config.strategy.local_scene_graph_match_threshold,
            level_id=key,
            route_min_completions=self.config.strategy.level_route_min_completions,
            route_death_lookback=self.config.strategy.level_route_death_lookback,
        )
        self.graphs[key] = graph
        while len(self.graphs) > self.max_loaded:
            old_key, old = self.graphs.popitem(last=False)
            if old_key == key:
                self.graphs[old_key] = old
                break
            old.save()
        return graph

    def set_level(self, level_id: str, confidence: float) -> bool:
        threshold = float(self.config.strategy.level_route_min_identity_confidence)
        key = _bucket(level_id) if float(confidence) >= threshold else "UNIDENTIFIED"
        if key == self.current_level_id:
            self.current_confidence = float(confidence)
            return False
        self.current.save()
        self.current.reset_episode()
        self.current_level_id = key
        self.current_confidence = float(confidence)
        self.current = self._graph(key)
        self.current.reset_episode()
        return True

    def observe(self, frame: np.ndarray, world: WorldState) -> int:
        world.level_route_level_id = self.current_level_id
        return self.current.observe(frame, world)

    def report_plan(self, plan: ActionPlan, world: WorldState, executed: bool) -> None:
        self.current.report_plan(plan, world, executed)

    def report_terminal(self, reason: str) -> None:
        self.current.report_terminal(reason)

    def reset_episode(self) -> None:
        self.current.reset_episode()

    def save(self) -> None:
        for graph in self.graphs.values():
            graph.save()
