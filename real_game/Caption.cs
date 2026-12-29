using Godot;
using MegaCrit.Sts2.addons.mega_text;
using MegaCrit.Sts2.Core.AutoSlay.Helpers;
using MegaCrit.Sts2.Core.Nodes;

namespace RealGame;

/// <summary>One line over the picture, below the relics: what the agent does next and, smaller, what it nearly did.</summary>
static class Caption
{
    static Control? _box;
    static Label _next = null!, _others = null!;

    public static void Show(string next, string others)
    {
        _box ??= Build();
        (_next.Text, _others.Text, _others.Visible) = (next, others, others != "");
        _box.Show();
    }

    public static void Hide() => _box?.Hide();

    static Control Build()
    {
        var font = UiHelper.FindFirst<MegaLabel>(NRun.Instance!.GlobalUi.TopBar.Gold)!.GetThemeFont("font");  // the game's own
        (_next, _others) = (Text(font, 46, Colors.White), Text(font, 30, Colors.LightGray));  // of a picture 1080 high
        var line = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        line.AddThemeConstantOverride("separation", 28);
        line.AddChild(_next);
        line.AddChild(_others);
        var box = new PanelContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            AnchorLeft = 0.5f, AnchorRight = 0.5f, GrowHorizontal = Control.GrowDirection.Both, OffsetTop = 150, OffsetBottom = 150,
        };
        box.AddThemeStyleboxOverride("panel", new StyleBoxFlat
        {
            BgColor = new Color(0, 0, 0, 0.75f), ContentMarginLeft = 24, ContentMarginRight = 24, ContentMarginTop = 4, ContentMarginBottom = 4,
        });
        box.AddChild(line);
        var layer = new CanvasLayer { Layer = 100 };
        layer.AddChild(box);
        ((SceneTree)Engine.GetMainLoop()).Root.AddChild(layer);
        return box;
    }

    static Label Text(Font font, int size, Color color)
    {
        var label = new Label { VerticalAlignment = VerticalAlignment.Center };
        label.AddThemeFontOverride("font", font);
        label.AddThemeFontSizeOverride("font_size", size);
        label.AddThemeColorOverride("font_color", color);
        return label;
    }
}
