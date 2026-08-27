from __future__ import annotations

from dataclasses import dataclass

from .config import AppConfig
from .models import WeaponKind, WeaponVariant


@dataclass(frozen=True, slots=True)
class WeaponProfile:
    """Variant-specific combat rules for the original Steam SUPERHOT profile.

    Exact numeric values remain configurable because visual dry-fire/break feedback is still the
    final authority. The profile encodes the important structural differences: katana durability,
    shotgun pellet/spread and empty-gun melee, rifle burst lock, and the bat's fifth-attack throw.
    """

    variant: WeaponVariant
    kind: WeaponKind
    display_name: str
    ammo_min: int = 0
    ammo_max: int = 0
    burst_size: int = 1
    burst_duration_ms: int = 0
    partial_final_burst: bool = False
    pellets_per_shot: int = 1
    spread_degrees: float = 0.0
    melee_uses: int = 0
    infinite_melee: bool = False
    empty_melee_uses: int = 0
    auto_throw_after_melee: bool = False
    can_throw: bool = True
    melee_lethal: bool = False
    throw_lethal: bool = False
    can_slice_bullets: bool = False
    can_hit_multiple: bool = False
    preferred_min_height_fraction: float = 0.0
    preferred_max_height_fraction: float = 1.0

    @property
    def initial_melee_uses(self) -> int:
        return -1 if self.infinite_melee else max(0, int(self.melee_uses))


class WeaponProfileRegistry:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def get(self, variant: WeaponVariant, kind: WeaponKind | None = None) -> WeaponProfile:
        s = self.config.strategy
        if variant == WeaponVariant.KATANA:
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.MELEE,
                display_name="katana",
                infinite_melee=bool(s.weapon_katana_infinite_durability),
                melee_uses=0 if bool(s.weapon_katana_infinite_durability) else int(s.weapon_generic_melee_strikes),
                can_throw=True,
                melee_lethal=bool(s.weapon_katana_melee_lethal),
                throw_lethal=bool(s.weapon_katana_throw_lethal),
                can_slice_bullets=bool(s.weapon_katana_slice_bullets),
                preferred_min_height_fraction=float(s.weapon_katana_throw_min_height_fraction),
                preferred_max_height_fraction=float(s.weapon_katana_throw_max_height_fraction),
            )
        if variant == WeaponVariant.SHOTGUN:
            shells = max(1, int(s.weapon_shotgun_shells))
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.FIREARM,
                display_name="shotgun",
                ammo_min=shells,
                ammo_max=shells,
                pellets_per_shot=max(1, int(s.weapon_shotgun_pellets)),
                spread_degrees=max(0.0, float(s.weapon_shotgun_spread_degrees)),
                empty_melee_uses=max(0, int(s.weapon_shotgun_empty_melee_strikes))
                if bool(s.weapon_shotgun_empty_melee_enabled) else 0,
                can_throw=True,
                can_hit_multiple=True,
                preferred_min_height_fraction=float(s.weapon_shotgun_preferred_min_height_fraction),
                preferred_max_height_fraction=float(s.weapon_shotgun_preferred_max_height_fraction),
            )
        if variant == WeaponVariant.RIFLE:
            rounds = max(1, int(s.weapon_rifle_magazine_bullets))
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.FIREARM,
                display_name="rifle",
                ammo_min=rounds,
                ammo_max=rounds,
                burst_size=max(1, int(s.weapon_rifle_burst_size)),
                burst_duration_ms=max(0, int(s.weapon_rifle_burst_duration_ms)),
                partial_final_burst=bool(s.weapon_rifle_partial_final_burst),
                can_throw=True,
                preferred_min_height_fraction=float(s.weapon_rifle_preferred_min_height_fraction),
                preferred_max_height_fraction=float(s.weapon_rifle_preferred_max_height_fraction),
            )
        if variant == WeaponVariant.BASEBALL_BAT:
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.MELEE,
                display_name="baseball_bat",
                melee_uses=max(1, int(s.weapon_baseball_bat_strikes)),
                auto_throw_after_melee=bool(s.weapon_baseball_bat_auto_throw_fifth),
                can_throw=True,
                preferred_min_height_fraction=float(s.weapon_bat_throw_min_height_fraction),
                preferred_max_height_fraction=float(s.weapon_bat_throw_max_height_fraction),
            )
        if variant == WeaponVariant.PISTOL:
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.FIREARM,
                display_name="pistol",
                ammo_min=max(1, int(s.weapon_pistol_min_shots)),
                ammo_max=max(1, int(s.weapon_pistol_max_shots)),
            )
        if variant == WeaponVariant.PIPE:
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.MELEE,
                display_name="pipe",
                melee_uses=max(1, int(s.weapon_generic_melee_strikes)),
            )
        if variant == WeaponVariant.THROWABLE:
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.MELEE,
                display_name="throwable",
                melee_uses=0,
                can_throw=True,
            )
        if variant == WeaponVariant.FIST:
            return WeaponProfile(
                variant=variant,
                kind=WeaponKind.FIST,
                display_name="fists",
                infinite_melee=True,
                can_throw=False,
            )
        if kind in {WeaponKind.FIREARM, WeaponKind.EMPTY_FIREARM}:
            guess = max(1, int(s.full_firearm_ammo_guess))
            return WeaponProfile(
                variant=WeaponVariant.UNKNOWN_FIREARM,
                kind=WeaponKind.FIREARM,
                display_name="unknown_firearm",
                ammo_min=max(1, guess - 2),
                ammo_max=guess,
            )
        if kind == WeaponKind.MELEE:
            return WeaponProfile(
                variant=WeaponVariant.UNKNOWN_MELEE,
                kind=WeaponKind.MELEE,
                display_name="unknown_melee",
                melee_uses=max(1, int(s.weapon_generic_melee_strikes)),
            )
        return WeaponProfile(
            variant=WeaponVariant.UNKNOWN,
            kind=WeaponKind.UNKNOWN,
            display_name="unknown",
            can_throw=False,
        )
