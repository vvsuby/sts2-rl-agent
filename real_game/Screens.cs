using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Potions;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace RealGame;

/// <summary>
/// What the game shows: a decision for the agent, by the headless engine's name, or, with <c>Step</c>, a button that the
/// engine's automatic steps press without asking (take the gold, open the chest, leave a finished room).
/// </summary>
sealed record Open(string What, GodotObject On, Action? Step = null, IEnumerable<CardModel>? Cards = null, params string[] Offer);

/// <summary>A screen, or the hand, that asks for cards. <c>Id</c> is another object for every request.</summary>
sealed record Selection(object Id, Node On, IReadOnlyList<CardModel> Cards, int Min, int Max, Action<CardModel> Click);

/// <summary>
/// Reads the game's screens and presses their buttons, as a player would. The order of the automatic steps is the one of
/// the headless engine (RunSimulator.cs), so that both sides stop at the same decisions.
/// </summary>
static class Screens
{
    const double Limit = 120;

    static double _now;                                     // the game's own clock, in seconds: a film runs at another speed than the wall clock
    static double _pace;                                    // how long an announced action waits; 0: nobody looks on
    static Task? _pending;                                  // the last thing started that is no action in the game's queue: a purchase
    static (object? Id, bool Nothing) _chosen;              // the selection whose cards are clicked; what is left is its confirm button
    static readonly HashSet<Reward> Declined = new();       // rewards left lying: their screen still shows them
    static Reward? _cardReward;                             // the one whose cards are shown
    static AbstractRoom? _leaving;                          // the shop or rest site the agent is done with

    /// <summary>The decision the game waits at.</summary>
    public static Open? Shown { get; private set; }

    public static List<string> State() => Fingerprint.Of(Shown!.What, Shown.Cards, Shown.Offer);

    public static void NewRun(double pace)
    {
        (_pace, _pending, _chosen, _cardReward, _leaving, Shown) = (pace, null, default, null, null, null);
        Declined.Clear();
    }

    static RunState Run => RunManager.Instance.DebugOnlyGetState() ?? throw new InvalidOperationException("no run in progress");
    static Player Me => Run.Players[0];

    // ---------------------------------------------------------------- waiting

    static async Task Frame()
    {
        var tree = (SceneTree)Engine.GetMainLoop();
        await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        _now += tree.Root.GetProcessDeltaTime();
    }

    public static async Task Until(Func<bool> done, string what)
    {
        for (double end = _now + Limit; !done(); await Frame())
            if (_now > end) throw new TimeoutException($"no {what} after {Limit} s: {Where()}");
    }

    /// <summary>Stands still for the pace, half as long in a fight, with the agent's next action written over the picture.</summary>
    /// <returns>The number of the frame in which the text appears: of the picture, in a film by --write-movie.</returns>
    public static async Task<ulong> Announce(string next, string others)
    {
        ulong frame = Engine.GetProcessFrames();
        Caption.Show(next, others);
        for (double end = _now + (CombatManager.Instance.IsInProgress ? _pace / 2 : _pace); _now < end;) await Frame();
        Caption.Hide();
        return frame;
    }

    /// <summary>Lets the game play on, doing what the engine does by itself, until it waits for a decision.</summary>
    public static async Task Settle()
    {
        double start = _now, since = _now, pressedAt = _now;
        (string?, GodotObject?) last = default, pressed = default;
        for (int frames = 0; ;)
        {
            await Frame();
            if (_pending is { IsFaulted: true }) await _pending;
            if (_now - start > Limit) throw new TimeoutException($"nothing to decide after {Limit} s: {Where()}");
            var now = Look();
            var seen = (now?.What, now?.On);
            if (seen != last) (last, frames, since) = (seen, 0, _now);
            if (now == null || ++frames < 3) continue;  // a screen between two others stands for a frame or two
            if (now.Step == null)
            {
                Shown = now;
                return;
            }
            if (_now - since < _pace / 4) continue;                   // time to see it
            if (seen == pressed && _now - pressedAt < 1) continue;    // the last press may still work
            now.Step();
            (pressed, pressedAt) = (seen, _now);
        }
    }

    public static string Where()
    {
        var run = RunManager.Instance.DebugOnlyGetState();
        return $"modal {NModalContainer.Instance?.OpenModal?.GetType().Name ?? "none"}, " +
               $"overlay {NOverlayStack.Instance?.Peek()?.GetType().Name ?? "none"}, map {(NMapScreen.Instance is { IsOpen: true } ? "open" : "closed")}, " +
               $"room {run?.CurrentRoom?.GetType().Name ?? "none"}, action {RunManager.Instance.ActionExecutor?.CurrentlyRunningAction?.ToString() ?? "none"}, " +
               $"last decision {Shown?.What ?? "none"}";
    }

    // ---------------------------------------------------------------- what is open

    static bool Clickable(NClickableControl? c) =>
        c != null && GodotObject.IsInstanceValid(c) && c.IsEnabled && c.IsVisibleInTree() && c.MouseFilter != Control.MouseFilterEnum.Ignore;

    /// <summary>A step that presses <paramref name="button"/>, once that is possible.</summary>
    static Open? Press(string what, NClickableControl? button) => Clickable(button) ? new(what, button!, button!.ForceClick) : null;

    /// <summary>The game's queue holds an action: a card, a potion, a step on the map ...</summary>
    static bool Acting => !RunManager.Instance.ActionQueueSet.IsEmpty || RunManager.Instance.ActionExecutor.IsRunning;

    /// <summary>Null: the game is busy, or shows something the mod does not know (then the time limit names it).</summary>
    static Open? Look()
    {
        if (NGame.Instance is not { Transition.InTransition: false } || NRun.Instance == null || !RunManager.Instance.IsInProgress
            || RunManager.Instance.IsChangingRooms || NModalContainer.Instance?.OpenModal != null) return null;
        if (NMapScreen.Instance is { IsOpen: true } map) return Map(map);  // it opens above the finished room and its overlays
        var top = NOverlayStack.Instance?.Peek();
        if (top is NGameOverScreen end) return new("game_over", end);
        if (Asked() is { } asked) return Select(asked);  // the action that asks is still in the queue
        if (Acting) return null;
        switch (top)
        {
            case null: break;
            case NRewardsScreen s: return Rewards(s);
            case NCardRewardSelectionScreen s: return CardReward(s);
            case NChooseABundleSelectionScreen s: return Bundles(s);
            case NCrystalSphereScreen s: return Sphere(s);
            default: return null;
        }
        if (_pending is { IsCompleted: false }) return null;
        if (CombatManager.Instance.IsInProgress) return Fight();
        if (NRun.Instance.EventRoom is { } e) return Event(e);
        if (NRun.Instance.RestSiteRoom is { } rest) return RestSite(rest);
        if (NRun.Instance.MerchantRoom is { } shop) return Shop(shop.MerchantButton, shop.Inventory, shop.ProceedButton);
        if (NRun.Instance.TreasureRoom is { } treasure) return Treasure(treasure);
        return null;
    }

    static Open? Map(NMapScreen map)
    {
        if (Acting || map.IsTraveling || !map.IsTravelEnabled || Hidden.MapScroll[map]?.IsRunning() == true) return null;
        // Ascension 10: the only way from the last act's first boss leads to the second
        if (Run.Map.SecondBossMapPoint is { } second && Run.CurrentMapPoint == Run.Map.BossMapPoint)
            return Press("go to the second boss", Hidden.MapPoints[map][second.coord]);
        return new("map_select", map);
    }

    static Open? Fight()
    {
        var ui = NCombatRoom.Instance?.Ui;
        return Me.Creature.IsAlive && Me.PlayerCombatState?.Phase == PlayerTurnPhase.Play && ui is { EndTurnButton.IsEnabled: true, Hand.InCardPlay: false }
               && (bool)Hidden.CardActionsAllowed.Invoke(ui.Hand, null)! ? new("combat_play", ui) : null;
    }

    static Open? Rewards(NRewardsScreen s)
    {
        var buttons = Hidden.RewardButtons[s].Cast<NRewardButton>().ToList();
        if (buttons.Any(b => !b.IsEnabled)) return null;  // one is being collected
        bool ofRoom = Hidden.RewardsOfRoom[s];
        var left = buttons.Where(b => !Declined.Contains(b.Reward!)).ToList();
        // The engine's order: what needs no choice; a potion the full belt does not take; after a fight the cards, then the
        // rest (an event's rewards: as they are listed)
        var next = left.Find(b => b.Reward is GoldReward or RelicReward || b.Reward is PotionReward && Me.HasOpenPotionSlots);
        if (next == null && left.Select(b => b.Reward).OfType<PotionReward>().FirstOrDefault() is { } potion)
            return new("potion_reward", s, null, null, potion.Potion!.Id.ToString());
        next ??= (ofRoom ? left.Find(b => b.Reward is CardReward) : null) ?? left.FirstOrDefault();
        if (next != null)
            return Press("take a reward", next) is { } take ? take with { Step = () => { _cardReward = next.Reward; next.ForceClick(); } } : null;
        // The engine's run ends with the last boss. The game goes on to the Architect, where nothing is left to decide.
        if (ofRoom && Run.CurrentActIndex == Run.Acts.Count - 1 && Run.CurrentMapPoint == (Run.Map.SecondBossMapPoint ?? Run.Map.BossMapPoint))
            return new("game_over", s);
        return Press("leave the rewards", Hidden.RewardsProceed[s]);
    }

    static Open? CardReward(NCardRewardSelectionScreen s) =>
        Hidden.CardRewardChoice[s] is { Task.IsCompleted: false }
            ? new("card_reward", s, null, Hidden.CardReward[s].Select(c => c.Card),
                  Hidden.CardRewardOthers[s].Select(o => o.OptionId).Where(id => id != "Skip").ToArray())
            : null;

    static Open? Bundles(NChooseABundleSelectionScreen s)
    {
        if (_chosen.Id == s) return Press("confirm", UiHelper.FindAll<NConfirmButton>(s).Find(Clickable));
        var bundles = Hidden.Bundles[s];
        return new("bundle_select", s, null, bundles.SelectMany(b => b), $"bundles of {string.Join(",", bundles.Select(b => b.Count))}");
    }

    static Open? Sphere(NCrystalSphereScreen s)
    {
        if (_pending is { IsCompleted: false }) return null;
        var grid = Hidden.Sphere[s];
        return grid.IsFinished ? Press("leave the sphere", Hidden.SphereProceed[s]) : new("crystal_sphere", s, null, null, Fingerprint.Grid(grid));
    }

    static Selection? Asked()
    {
        switch (NOverlayStack.Instance?.Peek())
        {
            case NChooseACardSelectionScreen s:
                return new(s, s, Hidden.ChooseCards[s], Hidden.ChooseCanSkip[s] ? 0 : 1, 1,
                    c => Pressed(UiHelper.FindAll<NCardHolder>(s).First(h => h.CardModel == c)));
            case NCardGridSelectionScreen s:
                var grid = (CardSelectorPrefs)Hidden.GridPrefs[s.GetType()].GetValue(s)!;
                return new(s, s, s is NCombatPileCardSelectScreen p ? InPile(p) : Hidden.GridCards[s], grid.MinSelect, grid.MaxSelect,
                    c => Hidden.GridCardClicked.Invoke(s, [c]));  // what a click on a card of the grid calls; only the visible rows have nodes
            case null when NPlayerHand.Instance is { IsInCardSelection: true } hand:
                var prefs = Hidden.HandPrefs[hand];
                return new(Hidden.HandSelection[hand]!, hand, Me.PlayerCombatState!.Hand.Cards.Where(Hidden.HandFilter[hand] ?? (_ => true)).ToList(),
                    prefs.MinSelect, prefs.MaxSelect, c => Pressed(hand.GetCardHolder(c)!));
        }
        return null;
    }

    /// <summary>The cards of a selection from a pile, in the order in which the game offers them to a card selector (CardSelectCmd.FromCombatPile).</summary>
    static List<CardModel> InPile(NCombatPileCardSelectScreen s)
    {
        var pile = Hidden.PileOfGrid[s];
        var cards = pile.Cards.Where(Hidden.PileFilter[s] ?? (_ => true));
        return (pile.Type == PileType.Draw ? cards.OrderBy(c => c.Rarity).ThenBy(c => c) : cards).ToList();
    }

    static void Pressed(NCardHolder holder) => holder.EmitSignal(NCardHolder.SignalName.Pressed, holder);

    static Open? Select(Selection s)
    {
        if (_chosen.Id == s.Id)
        {
            // Some screens finish with the last card; others have a confirm button, or show a preview with its own one on top
            NClickableControl? end = UiHelper.FindAll<NConfirmButton>(s.On).Where(Clickable)
                .OrderByDescending(b => s.On.GetPathTo(b).ToString().Contains("Preview")).FirstOrDefault();
            if (end == null && _chosen.Nothing)
                end = (NClickableControl?)UiHelper.FindAll<NChoiceSelectionSkipButton>(s.On).Find(Clickable) ?? UiHelper.FindAll<NBackButton>(s.On).Find(Clickable);
            return Press("confirm", end);
        }
        if (s.On is NChooseACardSelectionScreen choose && Time.GetTicksMsec() - Hidden.ChooseOpened[choose] <= 350) return null;  // ignores clicks so long
        if (s.Cards.Count == 1 && s.Min >= 1) return new("the only card", s.On, () => Pick(s, s.Cards));  // the engine does not ask
        return new("card_select", s.On, null, s.Cards, $"select {s.Min} to {s.Max}");
    }

    static void Pick(Selection s, IReadOnlyList<CardModel> cards)
    {
        _chosen = (s.Id, cards.Count == 0);
        foreach (var c in cards) s.Click(c);
    }

    static Open? Event(NEventRoom room)
    {
        if (room.CustomEventNode is NFakeMerchant fake)
            return fake.MerchantButton.Visible ? Shop(fake.MerchantButton, fake.Inventory, Hidden.FakeShopProceed[fake])
                                               : Press("leave the event", Hidden.FakeShopProceed[fake]);  // after the fight
        var events = RunManager.Instance.EventSynchronizer;
        if (room.Layout is not { } layout || Hidden.EventTasks[events].Any(t => !t.IsCompleted)) return null;
        if (layout is NAncientEventLayout talk && Hidden.NextLine[talk] is { Visible: true } next)
            return Press($"line {Hidden.Line[talk]}", next);
        var buttons = layout.OptionButtons.ToList();
        if (buttons is [{ Option.IsProceed: true } done]) return Press("leave the event", done);
        return buttons.Count > 0 && buttons.Select(b => b.Option).SequenceEqual(events.GetLocalEvent().CurrentOptions)
               && buttons.All(b => b.Option.IsLocked || Clickable(b)) ? new("event_choice", room) : null;
    }

    static Open? RestSite(NRestSiteRoom room)
    {
        if (room.Options.Count == 0 || _leaving == Run.CurrentRoom) return Press("leave the rest site", room.ProceedButton);
        return room.Options.All(o => room.GetButtonForOption(o) is { } b && Clickable(b) && !Hidden.Resting[b]) ? new("rest_site", room) : null;
    }

    static Open? Shop(NMerchantButton keeper, NMerchantInventory rug, NProceedButton proceed)
    {
        if (Me.Relics.OfType<LordsParasol>().Any(r => r.LastPurchaseEverythingTask is { IsCompleted: false })) return null;  // it opens the rug and buys
        if (_leaving == Run.CurrentRoom) return rug.IsOpen ? Press("close the shop", Hidden.ShopBack[rug]) : Press("leave the shop", proceed);
        if (!rug.IsOpen) return Press("open the shop", keeper);
        return Clickable(Hidden.ShopBack[rug]) ? new("shop", rug) : null;
    }

    static Open? Treasure(NTreasureRoom room)
    {
        if (Hidden.ChestRelicsOpen[room]) return Press("take the relic", Hidden.ChestRelics[room].HoldersInUse.FirstOrDefault(h => h.Index == 0));
        return Press("open the chest", Hidden.Chest[room]) ?? (room.ProceedButton.IsSkip ? null : Press("leave the chest", room.ProceedButton));
    }

    // ---------------------------------------------------------------- the engine's 21 actions

    /// <summary>Waits for the end of a button's animation.</summary>
    static Task Ready(NClickableControl button) => Until(() => Clickable(button), $"{button.GetType().Name} to click");

    static async Task Click(NClickableControl button)
    {
        await Ready(button);
        button.ForceClick();
    }

    /// <summary>Does what the agent decided. The arguments are the engine's: indices into the game's own lists, not places on the screen.</summary>
    public static async Task Act(string action, JsonObject args)
    {
        int I(string name) => (int?)args[name] ?? throw new ArgumentException($"{action} needs {name}");
        var top = NOverlayStack.Instance?.Peek();
        switch (action)
        {
            case "select_map_node":
                await Click(Hidden.MapPoints[NMapScreen.Instance!][new MapCoord(I("col"), I("row"))]);
                break;

            // fights
            case "play_card":
                var card = Me.PlayerCombatState!.Hand.Cards[I("card_index")];
                if (!card.TryManualPlay(card.TargetType == TargetType.AnyEnemy ? Target(args) : null))  // as NCardPlay.TryPlayCard at the end of a drag
                    throw new InvalidOperationException($"{card.Id} cannot be played");
                break;
            case "end_turn":
                await Click(NCombatRoom.Instance!.Ui.EndTurnButton);
                break;

            // potions
            case "use_potion":
                await UsePotion(Me.Potions.ElementAt(I("potion_index")), args);
                break;
            case "discard_potion":
                await Click(Hidden.PotionDiscard[await Popup(Me.Potions.ElementAt(I("potion_index")))]);
                break;
            case "take_potion":  // makes room: the reward is then taken like any other
                var held = Me.Potions.ElementAt(I("potion_index"));
                if (held is BloodPotion or FruitJuice) await UsePotion(held, args);
                else await Click(Hidden.PotionDiscard[await Popup(held)]);
                break;
            case "skip_potion":
                Declined.Add(Hidden.RewardButtons[(NRewardsScreen)top!].Cast<NRewardButton>().Select(b => b.Reward!).First(r => r is PotionReward && !Declined.Contains(r)));
                break;

            // card rewards
            case "select_card_reward":
                var reward = (NCardRewardSelectionScreen)top!;
                Pressed(reward.GetCardHolder(Hidden.CardReward[reward][I("card_index")].Card));
                break;
            case "skip_card_reward":
                await Click(OtherButton((NCardRewardSelectionScreen)top!, "Skip"));
                Declined.Add(_cardReward!);
                break;
            case "card_reward_option":
                await Click(OtherButton((NCardRewardSelectionScreen)top!, (string)args["option"]!));
                break;

            // selections
            case "select_cards":
                var asked = Asked()!;
                Pick(asked, args["indices"]!.ToString().Split(',', StringSplitOptions.RemoveEmptyEntries).Select(i => asked.Cards[int.Parse(i)]).ToList());
                break;
            case "skip_select":
                Pick(Asked()!, []);
                break;
            case "select_bundle":
                var bundles = (NChooseABundleSelectionScreen)top!;
                await Click(UiHelper.FindAll<NCardBundle>(bundles).First(b => b.Bundle == Hidden.Bundles[bundles][I("bundle_index")]).Hitbox);
                _chosen = (bundles, false);
                break;
            case "crystal_sphere_click":
                var sphere = (NCrystalSphereScreen)top!;
                await Click((args["tool"]?.ToString() == "small" ? Hidden.SphereSmall : Hidden.SphereBig)[sphere]);
                var cell = UiHelper.FindAll<NCrystalSphereCell>(sphere).First(c => c.Entity.X == I("x") && c.Entity.Y == I("y"));
                await Ready(cell);
                _pending = (Task)Hidden.SphereCellClicked.Invoke(sphere, [cell])!;  // what the click calls, with its end to wait for
                break;

            // rooms
            case "choose_option" when NRun.Instance!.RestSiteRoom is { } rest:
                await Click(rest.GetButtonForOption(rest.Options[I("option_index")])!);
                break;
            case "choose_option":
                var option = RunManager.Instance.EventSynchronizer.GetLocalEvent().CurrentOptions[I("option_index")];
                if (option.IsLocked) throw new InvalidOperationException($"{option.TextKey} is locked");
                await Click(NRun.Instance.EventRoom!.Layout!.OptionButtons.First(b => b.Option == option));
                break;
            case "buy_card":
                await Buy(Rug.Inventory!.CharacterCardEntries.Concat(Rug.Inventory.ColorlessCardEntries).ElementAt(I("card_index")));
                break;
            case "buy_relic":
                await Buy(Rug.Inventory!.RelicEntries[I("relic_index")]);
                break;
            case "buy_potion":
                await Buy(Rug.Inventory!.PotionEntries[I("potion_index")]);
                break;
            case "remove_card":
                await Buy(Rug.Inventory!.CardRemovalEntry!);
                break;
            case "leave_room" or "proceed":
                _leaving = Run.CurrentRoom;
                break;
            default:
                throw new ArgumentException($"unknown action {action}");
        }
    }

    static Creature Target(JsonObject args)
    {
        var enemies = CombatManager.Instance.DebugOnlyGetState()!.Enemies.Where(e => e.IsAlive).ToList();
        return args["target_index"] is { } i ? enemies[(int)i] : enemies.Single();
    }

    static NClickableControl OtherButton(NCardRewardSelectionScreen s, string id)
    {
        int i = Hidden.CardRewardOthers[s].ToList().FindIndex(o => o.OptionId == id);
        if (i < 0) throw new InvalidOperationException($"this card reward has no {id} button");
        return Hidden.CardRewardOtherButtons[s].GetChildren().OfType<NCardRewardAlternativeButton>().Where(b => !b.IsQueuedForDeletion()).ElementAt(i);
    }

    static NMerchantInventory Rug =>
        NRun.Instance!.MerchantRoom?.Inventory ?? (NRun.Instance.EventRoom?.CustomEventNode as NFakeMerchant)?.Inventory ?? throw new InvalidOperationException("no shop here");

    static async Task Buy(MerchantEntry entry)
    {
        var slot = Rug.GetAllSlots().First(s => s.Entry == entry);
        await Ready(slot.Hitbox);
        _pending = (Task)Hidden.ShopSlotClicked.Invoke(slot, null)!;  // what the click calls, with its end to wait for
    }

    /// <summary>The menu that a click on a potion opens.</summary>
    static async Task<NPotionPopup> Popup(PotionModel potion)
    {
        var holder = NRun.Instance!.GlobalUi.TopBar.PotionContainer.Holders.First(h => h.Potion?.Model == potion);
        await Click(holder);
        await Until(() => Hidden.PotionPopup[holder] is { IsMarkedForRemoval: false } p && p.IsNodeReady(), "potion menu");
        return Hidden.PotionPopup[holder]!;
    }

    static async Task UsePotion(PotionModel potion, JsonObject args)
    {
        var popup = await Popup(potion);
        var use = Hidden.PotionUse[popup];
        if (potion.TargetType != TargetType.AnyEnemy)
        {
            await Click(use);
            return;
        }
        // The button starts the aiming with the mouse, whose click on the enemy ends in this call (NPotionHolder.TargetNode)
        await Ready(use);
        popup.Remove();
        potion.EnqueueManualUse(Target(args));
    }
}
