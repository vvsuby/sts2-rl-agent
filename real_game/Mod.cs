using System.Net;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Platform.Steam;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Settings;
using MegaCrit.Sts2.Core.Unlocks;

namespace RealGame;

/// <summary>
/// The mod: a server on this computer's loopback address that plays the game on its own screens. One JSON object per line,
/// the commands and action names of the headless engine. In a normal start of the game it does nothing.
/// </summary>
[ModInitializer(nameof(Start))]
public static class Mod
{
    public static void Start()
    {
        // Only in the session that scripts/real_game.py --launch starts: without Steam, with a data folder of its own
        if (SteamInitializer.Initialized || !int.TryParse(System.Environment.GetEnvironmentVariable("STS2_REAL_GAME_PORT"), out int port))
        {
            Log.Info("[real_game] Not started by scripts/real_game.py: the mod does nothing.");
            return;
        }
        RuntimeHelpers.RunClassConstructor(typeof(Hidden).TypeHandle);  // another version of the game fails here, by the member's name
        new Thread(() => Serve(port)) { IsBackground = true }.Start();
        Log.Info($"[real_game] Listening on 127.0.0.1:{port}.");
    }

    static void Serve(int port)
    {
        var listener = new TcpListener(IPAddress.Loopback, port);
        listener.Start();
        while (true)
        {
            try
            {
                using var client = listener.AcceptTcpClient();
                using var reader = new StreamReader(client.GetStream());
                using var writer = new StreamWriter(client.GetStream()) { AutoFlush = true, NewLine = "\n" };
                while (reader.ReadLine() is { } line)
                {
                    var answer = new TaskCompletionSource<string>();
                    Callable.From(() => Answer(line, answer)).CallDeferred();  // the game may only be touched on its own thread
                    writer.WriteLine(answer.Task.Result);
                }
            }
            catch (IOException) { }  // the script is gone: wait for the next one
        }
    }

    static async void Answer(string line, TaskCompletionSource<string> answer)
    {
        JsonObject result;
        try
        {
            result = await Do(JsonNode.Parse(line)!.AsObject());
        }
        catch (Exception e)
        {
            Log.Error($"[real_game] {line}: {e}");
            result = new() { ["type"] = "error", ["message"] = $"{e.GetType().Name}: {e.Message} ({Screens.Where()})" };
        }
        answer.SetResult(result.ToJsonString());
    }

    static async Task<JsonObject> Do(JsonObject cmd)
    {
        ulong? announced = null;
        switch ((string?)cmd["cmd"])
        {
            case "hello":
                return new() { ["type"] = "hello", ["game"] = ReleaseInfoManager.Instance.ReleaseInfo?.Version };
            case "start_run":
                await StartRun((string)cmd["character"]!, (string)cmd["seed"]!, (int)cmd["ascension"]!, (double?)cmd["pace"] ?? 0);
                break;
            case "action":
                if ((string?)cmd["say"] is { } next) announced = await Screens.Announce(next, (string?)cmd["others"] ?? "");
                await Screens.Act((string)cmd["action"]!, cmd["args"] as JsonObject ?? new());
                break;
            case "settle":  // waits once more: did the last answer come too early?
                break;
            case "fingerprint":
                return new() { ["type"] = "fingerprint", ["fingerprint"] = new JsonArray(Screens.State().Select(x => (JsonNode?)x).ToArray()) };
            case "abandon":
                await NGame.Instance!.ReturnToMainMenu();
                return new() { ["type"] = "ok" };
            case "quit":
                NGame.Instance!.Quit();
                return new() { ["type"] = "ok" };
            default:
                throw new ArgumentException($"unknown command {cmd["cmd"]}");
        }
        await Screens.Settle();
        return new() { ["type"] = "decision", ["decision"] = Screens.Shown!.What, ["frame"] = announced };
    }

    /// <summary>
    /// A new run by the game's own call, without a save. The character screen is left out: it takes the unlocks, the highest
    /// ascension and the first acts from the profile, which is empty here. All three are given as in the headless engine
    /// (RunSimulator.StartRun): everything unlocked, any ascension, the acts drawn from the seed.
    /// </summary>
    /// <param name="pace">For people who look on: seconds to stand still before an action. 0: as fast as the game can.</param>
    static async Task StartRun(string character, string seed, int ascension, double pace)
    {
        await Screens.Until(() => NGame.Instance != null, "first scene");
        var game = NGame.Instance!;
        await game.GameStartupComplete;
        if (RunManager.Instance.IsInProgress) await game.ReturnToMainMenu();
        await Screens.Until(() => game.MainMenu is { } menu && menu.IsVisibleInTree() && !game.Transition.InTransition, "main menu");
        NModalContainer.Instance?.Clear();
        SaveManager.Instance.SetFtuesEnabled(false);
        SaveManager.Instance.PrefsSave.FastMode = pace > 0 ? FastModeType.Normal : FastModeType.Instant;  // the game itself turns Instant down to Fast when it starts
        Screens.NewRun(pace);

        var model = ModelDb.AllCharacters.Single(c => c.Id.Entry.Equals(character, StringComparison.OrdinalIgnoreCase));
        var acts = ActModel.GetRandomList(new Rng(StringHelper.GetDeterministicHashCode(seed), "act_selection"), UnlockState.all, isMultiplayer: true).ToList();
        await game.StartNewSingleplayerRun(Player.CreateForNewRun(model, UnlockState.all, 1uL), shouldSave: false, acts, [], seed,
            GameMode.Standard, isCustomGame: false, ascension);
    }
}
