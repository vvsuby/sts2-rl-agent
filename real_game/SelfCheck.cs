using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;

namespace RealGame;

/// <summary>"dotnet real_game.dll &lt;the game's data folder&gt;" checks, without starting the game, that everything the mod uses of it is there.</summary>
static class SelfCheck
{
    static int Main(string[] args)
    {
        AssemblyLoadContext.Default.Resolving += (context, name) =>
            Path.Combine(Path.GetFullPath(args[0]), name.Name + ".dll") is var path && File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
        return Check();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]  // the game's assemblies are found only once Main has said where
    static int Check()
    {
        try
        {
            RuntimeHelpers.RunClassConstructor(typeof(Hidden).TypeHandle);  // the private members, by name and type
            const BindingFlags all = BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
            foreach (var type in typeof(Mod).Assembly.GetTypes().Where(t => !t.ContainsGenericParameters))  // the public ones: compile every method
                foreach (var method in type.GetMethods(all).Where(m => !m.IsAbstract && !m.ContainsGenericParameters))
                    RuntimeHelpers.PrepareMethod(method.MethodHandle);
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"This version of the game does not fit the mod: {(e.InnerException ?? e).Message}");
            return 1;
        }
        Console.WriteLine($"All {typeof(Hidden).GetFields(BindingFlags.Static | BindingFlags.Public).Length} private members are there.");
        return 0;
    }
}
