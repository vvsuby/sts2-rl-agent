"""Per-act configuration: room counts, encounter pools, event pools, boss pools.

Based on decompiled MegaCrit.Sts2.Core.Models.Acts source.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ActConfig:
    """Configuration for a single act."""

    act_index: int
    num_rooms: int  # Number of room rows (used as mapLength input)
    num_weak_encounters: int = 3  # C# NumberOfWeakEncounters (3 for Acts 0/3, 2 for Acts 1/2)
    boss_ids: list[str] = field(default_factory=list)
    elite_ids: list[str] = field(default_factory=list)
    weak_encounter_ids: list[str] = field(default_factory=list)
    strong_encounter_ids: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)


# ── Act definitions ───────────────────────────────────────────────────

# NOTE on indexing: the sim uses ``current_act_index = 0`` for the FIRST act
# the player encounters (game's "Act 1" / Overgrowth), 1 for game Act 2 (Hive),
# 2 for game Act 3 (Glory). So ``acts[0]`` *is* game Act 1.
#
# The C# game has no "Act 0" -- our variable names ACT_0/1/2 refer to the
# list-index position, not to any in-game label. STS2 also has Underdocks as
# an alternate Act 1 (unlocked progression), not modelled here yet.


ACT_0 = ActConfig(
    # Game Act 1: Overgrowth.
    # Source: decompiled_v0_106_1/MegaCrit/sts2/Core/Models/Acts/Overgrowth.cs
    act_index=0,
    num_rooms=15,  # Overgrowth.BaseNumberOfRooms = 15
    num_weak_encounters=3,  # Overgrowth.NumberOfWeakEncounters = 3
    # boss/elite/encounter id lists are *documentation only* -- the actual
    # encounter pools come from sts2_env/encounters/act1.py via
    # _get_encounter_pools(). Only event_ids is consumed.
    boss_ids=["Vantom", "CeremonialBeast", "TheKin"],
    elite_ids=["BygoneEffigy", "Byrdonis", "PhrogParasite"],
    weak_encounter_ids=[
        "NibbitsWeak", "SlimesWeak", "ShrinkerBeetleWeak", "FuzzyWurmCrawlerWeak",
    ],
    strong_encounter_ids=[
        "CubexConstructNormal", "FlyconidNormal", "FogmogNormal",
        "InkletsNormal", "MawlerNormal", "NibbitsNormal",
        "OvergrowthCrawlers", "RubyRaidersNormal", "SlimesNormal",
        "SlitheringStranglerNormal", "SnappingJaxfruitNormal", "VineShamblerNormal",
    ],
    # Authoritative: Overgrowth.AllEvents (13 events). Neow is an AncientEvent
    # handled at run start, not in this pool.
    event_ids=[
        "AromaOfChaos", "ByrdonisNest", "DenseVegetation",
        "JungleMazeAdventure", "LuminousChoir", "MorphicGrove",
        "SapphireSeed", "SunkenStatue", "TabletOfTruth",
        "UnrestSite", "Wellspring", "WhisperingHollow",
        "WoodCarvings",
    ],
)

ACT_1 = ActConfig(
    # Game Act 2: Hive.
    # Source: decompiled_v0_106_1/MegaCrit/sts2/Core/Models/Acts/Hive.cs
    act_index=1,
    num_rooms=14,  # Hive.BaseNumberOfRooms = 14
    num_weak_encounters=2,  # Hive.NumberOfWeakEncounters = 2
    boss_ids=["TheInsatiable", "KnowledgeDemon", "KaiserCrab"],
    elite_ids=[],  # TODO: populate from Hive.GenerateAllEncounters
    weak_encounter_ids=[],
    strong_encounter_ids=[],
    # Hive.AllEvents (10 events). Ancient events Orobas/Pael/Tezcatara are
    # handled separately as one-shot encounters during the act.
    event_ids=[
        "Amalgamator", "Bugslayer", "ColorfulPhilosophers",
        "ColossalFlower", "FieldOfManSizedHoles", "InfestedAutomaton",
        "LostWisp", "SpiritGrafter", "TheLanternKey", "ZenWeaver",
    ],
)

ACT_2 = ActConfig(
    # Game Act 3: Glory.
    # Source: decompiled_v0_106_1/MegaCrit/sts2/Core/Models/Acts/Glory.cs
    # NOTE: Doormaker was replaced by Aeonglass in v0.106.1.
    act_index=2,
    num_rooms=15,  # Glory.BaseNumberOfRooms
    num_weak_encounters=3,
    boss_ids=["Aeonglass", "Champ", "TheCollector"],
    elite_ids=[],  # TODO
    weak_encounter_ids=[],
    strong_encounter_ids=[],
    # Glory.AllEvents (7 events) + Tanx is an *AncientEvent* (one-shot).
    event_ids=[
        "BattlewornDummy", "GraveOfTheForgotten", "HungryForMushrooms",
        "Reflections", "RoundTeaParty", "Trial", "TinkerTime",
    ],
)

ALL_ACTS = [ACT_0, ACT_1, ACT_2]


def get_act_config(act_index: int) -> ActConfig:
    if 0 <= act_index < len(ALL_ACTS):
        return ALL_ACTS[act_index]
    raise ValueError(f"Invalid act index: {act_index}")
