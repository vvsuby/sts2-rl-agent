using System.Reflection;
using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.Potions;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Nodes.TreasureRooms;

namespace RealGame;

/// <summary>A private field of one of the game's classes; looked up once, so another version of the game fails at once and by name.</summary>
sealed class Field<TOwner, T> where TOwner : class
{
    readonly FieldInfo _field;

    public Field(string name)
    {
        _field = typeof(TOwner).GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
                 ?? throw new MissingFieldException(typeof(TOwner).Name, name);
        if (!typeof(T).IsAssignableFrom(_field.FieldType))
            throw new MissingFieldException($"{typeof(TOwner).Name}.{name} is a {_field.FieldType.Name}, not a {typeof(T).Name}");
    }

    public T this[TOwner owner] => (T)_field.GetValue(owner)!;
}

/// <summary>Every private member of the game that the mod reads or calls.</summary>
static class Hidden
{
    // rewards
    public static readonly Field<NRewardsScreen, List<Control>> RewardButtons = new("_rewardButtons");
    public static readonly Field<NRewardsScreen, NProceedButton> RewardsProceed = new("_proceedButton");
    public static readonly Field<NRewardsScreen, bool> RewardsOfRoom = new("_isTerminal");
    public static readonly Field<NCardRewardSelectionScreen, IReadOnlyList<CardCreationResult>> CardReward = new("_options");
    public static readonly Field<NCardRewardSelectionScreen, IReadOnlyList<CardRewardAlternative>> CardRewardOthers = new("_extraOptions");
    public static readonly Field<NCardRewardSelectionScreen, Control> CardRewardOtherButtons = new("_rewardAlternativesContainer");
    public static readonly Field<NCardRewardSelectionScreen, TaskCompletionSource<int?>?> CardRewardChoice = new("_completionSource");

    // selections of cards
    public static readonly Field<NCardGridSelectionScreen, IReadOnlyList<CardModel>> GridCards = new("_cards");
    public static readonly MethodInfo GridCardClicked = Method(typeof(NCardGridSelectionScreen), "OnCardClicked", typeof(void), typeof(CardModel));
    public static readonly Dictionary<Type, FieldInfo> GridPrefs = new[]
    {
        typeof(NSimpleCardSelectScreen), typeof(NCombatPileCardSelectScreen), typeof(NDeckCardSelectScreen),
        typeof(NDeckUpgradeSelectScreen), typeof(NDeckTransformSelectScreen), typeof(NDeckEnchantSelectScreen),
    }.ToDictionary(t => t, t => t.GetField("_prefs", BindingFlags.Instance | BindingFlags.NonPublic) is { } f && f.FieldType == typeof(CardSelectorPrefs)
        ? f : throw new MissingFieldException(t.Name, "_prefs"));
    public static readonly Field<NCombatPileCardSelectScreen, CardPile> PileOfGrid = new("_pile");
    public static readonly Field<NCombatPileCardSelectScreen, Func<CardModel, bool>?> PileFilter = new("_filter");
    public static readonly Field<NChooseACardSelectionScreen, IReadOnlyList<CardModel>> ChooseCards = new("_cards");
    public static readonly Field<NChooseACardSelectionScreen, bool> ChooseCanSkip = new("_canSkip");
    public static readonly Field<NChooseACardSelectionScreen, ulong> ChooseOpened = new("_openedTicks");
    public static readonly Field<NChooseABundleSelectionScreen, IReadOnlyList<IReadOnlyList<CardModel>>> Bundles = new("_bundles");
    public static readonly Field<NPlayerHand, CardSelectorPrefs> HandPrefs = new("_prefs");
    public static readonly Field<NPlayerHand, Func<CardModel, bool>?> HandFilter = new("_currentSelectionFilter");
    public static readonly Field<NPlayerHand, TaskCompletionSource<IEnumerable<CardModel>>?> HandSelection = new("_selectionCompletionSource");

    // fights
    public static readonly MethodInfo CardActionsAllowed = Method(typeof(NPlayerHand), "AreCardActionsAllowed", typeof(bool));
    public static readonly Field<NPotionHolder, NPotionPopup?> PotionPopup = new("_popup");
    public static readonly Field<NPotionPopup, NPotionPopupButton> PotionUse = new("_useButton");
    public static readonly Field<NPotionPopup, NPotionPopupButton> PotionDiscard = new("_discardButton");

    // rooms
    public static readonly Field<NMapScreen, Dictionary<MapCoord, NMapPoint>> MapPoints = new("_mapPointDictionary");
    public static readonly Field<NMapScreen, Tween?> MapScroll = new("_actAnimTween");
    public static readonly Field<EventSynchronizer, List<Task>> EventTasks = new("_pendingOptionTasks");
    public static readonly Field<NAncientEventLayout, NAncientDialogueHitbox> NextLine = new("_dialogueHitbox");
    public static readonly Field<NAncientEventLayout, int> Line = new("_currentDialogueLine");
    public static readonly Field<NTreasureRoom, NTreasureButton> Chest = new("_chestButton");
    public static readonly Field<NTreasureRoom, NTreasureRoomRelicCollection> ChestRelics = new("_relicCollection");
    public static readonly Field<NTreasureRoom, bool> ChestRelicsOpen = new("_isRelicCollectionOpen");
    public static readonly Field<NRestSiteButton, bool> Resting = new("_executingOption");
    public static readonly Field<NMerchantInventory, NBackButton> ShopBack = new("_backButton");
    public static readonly MethodInfo ShopSlotClicked = Method(typeof(NMerchantSlot), "OnSelected", typeof(Task));
    public static readonly Field<NFakeMerchant, NProceedButton> FakeShopProceed = new("_proceedButton");
    public static readonly Field<NCrystalSphereScreen, CrystalSphereMinigame> Sphere = new("_entity");
    public static readonly Field<NCrystalSphereScreen, NDivinationButton> SphereBig = new("_bigDivinationButton");
    public static readonly Field<NCrystalSphereScreen, NDivinationButton> SphereSmall = new("_smallDivinationButton");
    public static readonly Field<NCrystalSphereScreen, NProceedButton> SphereProceed = new("_proceedButton");
    public static readonly MethodInfo SphereCellClicked = Method(typeof(NCrystalSphereScreen), "OnCellClicked", typeof(Task), typeof(NCrystalSphereCell));

    static MethodInfo Method(Type owner, string name, Type result, params Type[] args) =>
        owner.GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly, args) is { } m && m.ReturnType == result
            ? m : throw new MissingMethodException(owner.Name, name);
}
