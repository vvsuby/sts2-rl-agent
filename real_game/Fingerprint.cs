using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace RealGame;

/// <summary>
/// The complete state of a run as text lines "path = value" in a fixed order. One source file, compiled into the mod
/// (the real game) and into the headless engine: two hosts that follow the same rules give the same lines.
/// A list is one line per element, "path[] = json", without the index: one card more is one line more.
/// </summary>
public static class Fingerprint
{
    /// <summary>What two hosts cannot agree on by nature, by the name in the run's save or the fight's state.</summary>
    public static readonly HashSet<string> Excluded = new()
    {
        "schema_version", "platform_type",                                  // of the build and the shop it was bought in
        "save_time", "start_time", "run_time", "win_time", "dailyTime", "num_reloads",  // clocks; how often a save was loaded
        "net_id", "playerId",                                               // the player's id on the platform
        "map_drawings",                                                     // lines drawn on the map screen
        "map_point_history",                                                // the run history page: the game's test mode does not fill it
        "pre_finished_room",                                                // set by the caller of ToSave
        "unlock_state",                                                     // the same constant on both sides (everything unlocked)
        "discovered_cards", "discovered_enemies", "discovered_epochs", "discovered_potions", "discovered_relics",  // new to this profile
        "nextChoiceIds", "nextRewardIds", "lastExecutedHookId", "lastExecutedActionId",  // counters of the network layer
        "EntrantNumber",                                                    // a number in the Trial event's title, not from the seed
    };

    /// <summary>Lists whose elements are large: written out line by line, with their index.</summary>
    static readonly HashSet<string> Expanded = new() { "acts", "players", "Players", "Creatures", "piles" };

    static readonly JsonSerializerOptions Options = new()
    {
        IncludeFields = true,  // the fight's state is made of public fields
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        TypeInfoResolver = new DefaultJsonTypeInfoResolver(),
        Converters = { new JsonStringEnumConverter(), new IdConverter() },
    };

    /// <param name="decision">What the player is asked for, by the engine's name.</param>
    /// <param name="cards">The cards on offer (reward, selection, bundles one after another).</param>
    /// <param name="offer">Whatever else is on offer.</param>
    public static List<string> Of(string decision, IEnumerable<CardModel>? cards = null, params string[] offer)
    {
        var lines = new List<string> { $"decision = {decision}" };
        lines.AddRange((cards ?? []).Select(c => $"offer.cards[] = {Json(c.ToSerializable())}"));
        lines.AddRange(offer.Concat(RoomOffer(decision)).Select(o => $"offer[] = {o}"));
        Add(lines, "run", JsonSerializer.SerializeToNode(RunManager.Instance.ToSave(null), Options));
        if (CombatManager.Instance.IsInProgress && RunManager.Instance.DebugOnlyGetState() is { } run)
        {
            Add(lines, "fight", JsonSerializer.SerializeToNode(NetFullCombatState.FromRun(run, null), Options));
            foreach (var c in run.Players[0].Creature.CombatState?.Creatures ?? [])  // not in NetFullCombatState
                if (c.Monster is { } m) lines.Add($"fight.moves[] = {m.Id}: {m.NextMove?.StateId}");
        }
        return lines;
    }

    /// <summary>What the room itself offers: event options, rest site options, goods with prices.</summary>
    static IEnumerable<string> RoomOffer(string decision)
    {
        var run = RunManager.Instance;
        switch (decision)
        {
            case "event_choice" when run.EventSynchronizer.GetLocalEvent() is { } e:
                yield return $"{e.Id} {string.Join(" ", e.DynamicVars.Values.Where(v => !Excluded.Contains(v.Name)).Select(v => $"{v.Name}={v.BaseValue:0.##}"))}";
                foreach (var o in e.CurrentOptions)  // the Doll Room passes the printed names of its dolls where the others pass a key
                    yield return $"{(e is DollRoom ? o.Title.LocEntryKey : o.TextKey)} {o.Relic?.Id} {(o.IsLocked ? "locked" : "")}";
                break;
            case "rest_site":
                foreach (var o in run.RestSiteSynchronizer.GetLocalOptions()) yield return $"{o.OptionId} {(o.IsEnabled ? "" : "disabled")}";
                break;
            case "shop":
                var shop = run.EventSynchronizer.GetLocalEvent() is FakeMerchant fake && run.DebugOnlyGetState()?.CurrentRoom is EventRoom
                    ? fake.Inventory : run.MerchantSynchronizer.GetLocalInventory();
                foreach (var g in shop.AllEntries)
                    yield return $"{(g switch {
                        MerchantCardEntry c when c.CreationResult != null => Json(c.CreationResult.Card.ToSerializable()),
                        MerchantRelicEntry r => r.Model?.Id.ToString(),
                        MerchantPotionEntry p => p.Model?.Id.ToString(),
                        _ => g.GetType().Name })} {(g.IsStocked ? g.Cost : "sold")}";
                break;
        }
    }

    /// <summary>The Crystal Sphere: what lies where, and which cells are still covered.</summary>
    public static string[] Grid(CrystalSphereMinigame g) =>
    [
        $"divinations {g.DivinationCount}",
        .. g.Items.Select(i => $"{i.GetType().Name} at {i.Position}"),
        $"covered {string.Join(" ", g.cells.Cast<CrystalSphereCell>().Where(c => c.IsHidden).Select(c => $"{c.X},{c.Y}"))}",
    ];

    static string Json(object value) => Strip(JsonSerializer.SerializeToNode(value, Options))!.ToJsonString(Options);

    static JsonNode? Strip(JsonNode? node)
    {
        if (node is JsonObject o)
            foreach (var name in o.Select(p => p.Key).ToList())
                if (Excluded.Contains(name)) o.Remove(name); else Strip(o[name]);
        else if (node is JsonArray a)
            foreach (var x in a) Strip(x);
        return node;
    }

    static void Add(List<string> lines, string path, JsonNode? node, string name = "")
    {
        switch (node)
        {
            case JsonObject o:
                foreach (var (key, value) in o)
                    if (!Excluded.Contains(key)) Add(lines, $"{path}.{key}", value, key);
                break;
            case JsonArray a when Expanded.Contains(name):
                for (int i = 0; i < a.Count; i++) Add(lines, $"{path}[{i}]", a[i]);
                break;
            case JsonArray a:
                lines.AddRange(a.Select(x => $"{path}[] = {Strip(x)?.ToJsonString(Options)}"));
                break;
            default:
                lines.Add($"{path} = {node?.ToJsonString(Options)}");
                break;
        }
    }

    sealed class IdConverter : JsonConverter<ModelId>
    {
        public override ModelId Read(ref Utf8JsonReader reader, Type type, JsonSerializerOptions options) => throw new NotSupportedException();
        public override void Write(Utf8JsonWriter writer, ModelId id, JsonSerializerOptions options) => writer.WriteStringValue(id.ToString());
    }
}
