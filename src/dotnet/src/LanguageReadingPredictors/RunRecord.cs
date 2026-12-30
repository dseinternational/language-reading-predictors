// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Axiotypic.Statistics.Bayesian;

namespace LanguageReadingPredictors;

/// <summary>What is needed to repeat a fit, saved beside its draws as <c>run.json</c>.</summary>
public sealed record RunRecord(
    string ModelId, string DataFile, string DataSha256, string RowSha256, int Rows, int Children,
    ulong Seed, int Chains, int Warmup, int Draws, double TargetAcceptance, bool Quick,
    DateTimeOffset Started, double SamplingSeconds, string Axiotypic, string Runtime, string Platform,
    IReadOnlyList<PriorSensitivity> AllPriors, PriorSensitivity? EffectPrior)
{
    /// <summary>The options for every JSON file that the program writes.</summary>
    public static JsonSerializerOptions Json { get; } = new()
    {
        WriteIndented = true,
        NewLine = "\n",
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.SnakeCaseLower) },
    };

    /// <summary>Records a fit that has just finished.</summary>
    /// <remarks>
    /// The sensitivity to the priors is here because draws read back from a file cannot give it. A fit that fails its checks has none.
    /// </remarks>
    public static RunRecord Create(string dataPath, CrossoverRows rows, Model model, Posterior fit, bool quick, DateTimeOffset started, double seconds)
    {
        var options = fit.Options;
        var passed = fit.CheckSampling(Checks.Limits(fit.Chains)).Passed;

        var version = typeof(Model).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion;
        return new RunRecord(CrossoverReport.ModelId, Path.GetFileName(dataPath), HashFile(dataPath),
            rows.Sha256, rows.Count, rows.ChildCount, options.Seed, options.Chains, options.Warmup, options.Draws, options.TargetAcceptance,
            quick, started, seconds, version.Split('+')[0], RuntimeInformation.FrameworkDescription, RuntimeInformation.RuntimeIdentifier,
            passed ? Sensitivity(CrossoverModel.Parameters) : [],
            // The Python version changes the prior of the effect alone.
            passed ? Sensitivity(["tau_t2"]).Single(s => s.Parameter == "tau_t2") : null);

        PriorSensitivity[] Sensitivity(string[] priors)
        {
            var result = model.Sensitivity(fit, priors);
            var reliable = new[] { result.WeakerPrior, result.StrongerPrior, result.WeakerLikelihood, result.StrongerLikelihood }
                .All(changed => changed.UpdateDiagnostics.WeightCheck.Passed);
            return [.. result.Quantities.Where(q => CrossoverModel.Parameters.Contains(q.Name))
                .Select(q => new PriorSensitivity(q.Name, q.Prior, q.Likelihood, reliable))];
        }
    }

    /// <summary>Returns the SHA-256 hash of a file.</summary>
    public static string HashFile(string path)
    {
        using var file = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(file));
    }
}

/// <summary>How far an estimate moves when the prior, or the likelihood, becomes slightly stronger or weaker.</summary>
/// <param name="Parameter">The parameter that is estimated.</param>
/// <param name="Prior">The score for the prior.</param>
/// <param name="Likelihood">The score for the likelihood.</param>
/// <param name="Reliable">Whether the draws were good enough to calculate the scores. If not, the scores mean nothing.</param>
public sealed record PriorSensitivity(string Parameter, double Prior, double Likelihood, bool Reliable)
{
    /// <summary>Which of the two moves the estimate.</summary>
    [JsonIgnore]
    public PriorInfluence Influence => Reliable ? Evidence.Influence(Prior, Likelihood) : PriorInfluence.Unknown;
}
