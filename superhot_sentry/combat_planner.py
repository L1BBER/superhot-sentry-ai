from __future__ import annotations

from dataclasses import dataclass

from .models import WeaponKind, WorldState


@dataclass(slots=True)
class TacticalIntent:
    goal: str = "explore"
    stage: str = "search"
    preferred_action: str = "wait_observe"
    target_track_id: int = 0
    confidence: float = 0.0
    sequence: tuple[str, ...] = ()


class TacticalSequencePlanner:
    """Maintains a short combat objective instead of unrelated frame-by-frame choices."""

    def __init__(self) -> None:
        self.intent = TacticalIntent()
        self._last_target = 0

    def reset(self) -> None:
        self.intent = TacticalIntent()
        self._last_target = 0

    def update(self, world: WorldState) -> TacticalIntent:
        enemy = max(
            world.enemies,
            key=lambda e: (
                e.enemy_combo_hits * 3.0
                + (2.0 if e.enemy_stunned else 0.0)
                + (1.2 if e.enemy_disarmed else 0.0)
                + ({"firing": 5.0, "burst_active": 5.2, "aiming": 3.8,
                    "running_to_weapon": 2.4, "rearming": 2.0}.get(e.enemy_weapon_state, 0.0)),
                e.threat_score, e.live_probability, e.h,
            ),
            default=None,
        )
        if world.projectile_imminent:
            direction = world.projectile_dodge_direction
            action = f"dodge_{direction}" if direction in {"left", "right", "back"} else "dodge_right"
            self.intent = TacticalIntent(
                goal="survive_projectile", stage="evade", preferred_action=action,
                target_track_id=int(enemy.track_id if enemy else 0), confidence=max(0.72, world.projectile_prediction_confidence),
                sequence=(action, "reacquire", "counterattack"),
            )
        elif enemy is not None:
            hfrac = enemy.h / max(1.0, world.frame_height)
            held = str(world.held_weapon_kind)
            variant = str(world.held_weapon_variant)
            phase = str(world.weapon_state)
            if phase == "rifle_burst_active":
                action = "move_right" if enemy.aim_point[0] <= world.center[0] else "move_left"
                self.intent = TacticalIntent(
                    "complete_rifle_burst", "burst_lock", action, enemy.track_id, 0.96,
                    (action, "track_target", "wait_burst_end", "confirm_outcome"),
                )
            elif phase == "bat_auto_throw_ready":
                self.intent = TacticalIntent(
                    "finish_with_bat_throw", "fifth_attack", "attack", enemy.track_id, 0.97,
                    ("aim_track", "attack", "confirm_outcome", "reacquire_weapon"),
                )
            elif phase == "shotgun_empty_melee":
                action = "attack" if hfrac >= 0.24 else "move_forward"
                self.intent = TacticalIntent(
                    "use_empty_shotgun_melee", "close_strike", action, enemy.track_id, 0.90,
                    (action, "confirm_outcome", "continue_or_throw"),
                )
            elif variant == "shotgun" and phase == "shotgun_ready":
                action = "attack" if 0.12 <= hfrac <= 0.58 else "move_forward"
                self.intent = TacticalIntent(
                    "shotgun_cone_attack", "spread_alignment", action, enemy.track_id, 0.91,
                    ("center_cluster", action, "confirm_multi_target_outcome"),
                )
            elif variant == "katana" and phase == "katana_ready" and enemy.enemy_combo_hits == 0:
                action = "attack" if hfrac >= 0.24 else ("throw" if 0.10 <= hfrac <= 0.42 else "move_forward")
                self.intent = TacticalIntent(
                    "katana_lethal_attack", "melee_or_throw", action, enemy.track_id, 0.92,
                    (action, "confirm_kill", "recover_katana_if_thrown"),
                )
            elif enemy.enemy_combo_hits > 0 and enemy.enemy_status in {"stunned", "disarmed", "recovering"}:
                if held == WeaponKind.FIREARM.value and world.weapon_attack_ready:
                    action = "attack"
                    sequence = ("aim_track", "attack", "confirm_outcome")
                elif hfrac >= (0.24 if held == WeaponKind.MELEE.value else 0.31):
                    action = "attack"
                    sequence = ("attack", "confirm_outcome", "continue_if_alive")
                else:
                    action = "move_forward"
                    sequence = ("chase_stunned", "attack", "confirm_outcome")
                self.intent = TacticalIntent(
                    "finish_mixed_takedown", enemy.enemy_status, action, enemy.track_id, 0.94, sequence
                )
            elif enemy.enemy_weapon_state in {"firing", "burst_active"}:
                if held == WeaponKind.FIREARM.value and world.weapon_attack_ready:
                    action = "attack"
                    sequence = ("snap_aim", "attack", "confirm_outcome")
                else:
                    action = "move_right" if enemy.aim_point[0] <= world.center[0] else "move_left"
                    sequence = (action, "close_or_disarm", "counterattack")
                self.intent = TacticalIntent(
                    "neutralize_active_shooter", enemy.enemy_weapon_state, action, enemy.track_id, 0.97, sequence
                )
            elif enemy.enemy_weapon_state == "aiming":
                action = "attack" if held == WeaponKind.FIREARM.value and world.weapon_attack_ready else "move_forward"
                self.intent = TacticalIntent(
                    "preempt_aiming_enemy", "pre_shot", action, enemy.track_id, 0.92,
                    (action, "disarm_or_kill", "confirm_outcome"),
                )
            elif enemy.enemy_weapon_state in {"running_to_weapon", "rearming"}:
                action = "attack" if hfrac >= 0.24 else "move_forward"
                self.intent = TacticalIntent(
                    "deny_enemy_weapon", enemy.enemy_weapon_state, action, enemy.track_id, 0.88,
                    ("intercept", action, "secure_weapon"),
                )
            elif held == WeaponKind.FIREARM.value:
                if not world.weapon_attack_ready:
                    self.intent = TacticalIntent("eliminate_target", "cycle_weapon", "move_left", enemy.track_id, 0.76, ("strafe", "wait_ready", "attack", "confirm_outcome"))
                else:
                    self.intent = TacticalIntent("eliminate_target", "aim_and_fire", "attack", enemy.track_id, 0.86, ("aim_track", "attack", "confirm_outcome", "pickup_weapon"))
            elif held in {WeaponKind.MELEE.value, WeaponKind.FIST.value, WeaponKind.UNKNOWN.value}:
                close = hfrac >= (0.24 if held == WeaponKind.MELEE.value else 0.31)
                if close:
                    self.intent = TacticalIntent("eliminate_target", "close_strike", "attack", enemy.track_id, 0.88, ("attack", "confirm_outcome", "pickup_weapon"))
                else:
                    side = "move_right" if enemy.aim_point[0] < world.center[0] else "move_left"
                    self.intent = TacticalIntent("close_distance_safely", "strafe_approach", side, enemy.track_id, 0.72, (side, "move_forward", "attack", "confirm_outcome"))
        elif world.items and world.held_weapon_kind in {WeaponKind.FIST.value, WeaponKind.EMPTY_FIREARM.value, WeaponKind.UNKNOWN.value}:
            self.intent = TacticalIntent("acquire_weapon", "pickup", "pickup", 0, 0.82, ("aim_track", "move_forward", "pickup", "local_sweep"))
        else:
            preferred = world.local_map_preferred_action if world.local_map_confidence >= 0.35 else "move_forward"
            self.intent = TacticalIntent("find_next_combat", "navigate", preferred, 0, max(0.45, world.local_map_confidence), (preferred, "scan", "advance"))
        world.tactical_goal = self.intent.goal
        world.tactical_stage = self.intent.stage
        world.tactical_preferred_action = self.intent.preferred_action
        world.tactical_confidence = self.intent.confidence
        world.tactical_target_track_id = self.intent.target_track_id
        return self.intent
