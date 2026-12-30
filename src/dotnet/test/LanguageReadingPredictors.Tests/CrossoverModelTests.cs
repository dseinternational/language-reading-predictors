// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Axiotypic.Content;
using Axiotypic.Statistics.Bayesian;
using Xunit;

namespace LanguageReadingPredictors.Tests;

public sealed class CrossoverModelTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("lrp-").FullName;
    private readonly CrossoverRows _rows = CrossoverRows.Read("rli_data_long.csv");

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    [Fact]
    public void Estimates_MatchThePythonFit()
    {
        var fit = CrossoverModel.Create(_rows).Sample(new NutsOptions(47) { Chains = 6, Warmup = 6000, Draws = 6000, TargetAcceptance = 0.95 }, cancellationToken: TestContext.Current.CancellationToken);

        Assert.True(fit.CheckSampling(Checks.Limits(fit.Chains)).Passed);
        var values = PythonComparison.Compare(fit, "python-reference.csv");
        Assert.Equal(179, values.Count);

        // Over 15 other seeds the largest score was between 3.3 and 4.3. A prior of Normal(0, 0.55) in place of
        // Normal(0, 0.5) for tau_t2 gives 13.5. The seed is fixed, but another processor can give other draws.
        Assert.All(values, value => Assert.InRange(value.Score, -5, 5));
    }

    [Fact]
    public void Report_FromSavedDrawsIsTheSame()
    {
        var (model, fit, run) = Fit(chains: 4, draws: 1000);
        fit = fit.WithLogLikelihoods(model.LogLikelihood(fit, CrossoverModel.Outcome, TestContext.Current.CancellationToken));
        Assert.True(Write(model, fit, run));
        var first = Files();

        using var stream = new MemoryStream();
        fit.Save(stream);
        stream.Position = 0;
        Assert.True(Write(CrossoverModel.Create(_rows), ParameterDraws.Load<Posterior>(stream), run));

        Assert.Equal(first, Files());
        Assert.Contains("## Results", first["report.md"], StringComparison.Ordinal);
    }

    [Fact]
    public void Report_GivesNoResultsWhenASamplingCheckFails()
    {
        AddOldResults();
        var (model, fit, run) = Fit(chains: 2, draws: 30);

        Assert.False(Write(model, fit, run));

        AssertNoResults("a sampling check failed");
    }

    [Theory]
    [InlineData(0.10, 0.04, true, "small changes to the prior move the effect")]
    [InlineData(0.10, 0.10, false, "was not reliable")]
    public void Report_GivesNoResultsWhenThePriorMayDriveTheEffect(double prior, double likelihood, bool reliable, string reason)
    {
        AddOldResults();
        var (model, fit, run) = Fit(chains: 4, draws: 1000);

        Assert.True(run.EffectPrior!.Reliable);
        Assert.False(Write(model, fit, run with { EffectPrior = new("tau_t2", prior, likelihood, reliable) }));

        AssertNoResults(reason);
    }

    [Fact]
    public void Console_ShowsEachPartUnderItsOwnHeading()
    {
        var text = new StringWriter();
        using (var console = new ConsoleContentWriter(text) { Files = SavedFiles.Never })
        {
            var report = new RunReport("Title", console);
            var first = report.Section("First");
            var second = report.Section("Second");
            first.Paragraph($"one");
            second.Paragraph($"two");
            first.Details("More", details => details.Paragraph($"three"));
        }

        string[] parts = ["First", "one", "Second", "two", "First (continued)", "More", "three"];
        Assert.Equal(parts, text.ToString().Split('\n', StringSplitOptions.TrimEntries).Where(parts.Contains));
    }

    [Fact]
    public void Comparison_AllowsForTheNumberOfDraws()
    {
        // The variance of a mean from 4,000 draws, and of one from 36,000 draws.
        var (_, fit, _) = Fit(chains: 4, draws: 1000);
        var error = fit["tau_t2_risk"].Summary(0, 0.89, TestContext.Current.CancellationToken).MonteCarloStandardError;

        var value = PythonComparison.Compare(fit, "python-reference.csv").Single(v => v is { Quantity: "tau_t2_risk", Statistic: "mean" });

        Assert.Equal(error * Math.Sqrt(1 + 4.0 / 36), value.Error, 12);
    }

    /// <summary>Adds results of an earlier fit, which must not stay beside a report that gives none.</summary>
    private void AddOldResults()
    {
        File.WriteAllText(Path.Combine(_folder, "quantities.csv"), "old");
        File.WriteAllText(Path.Combine(Directory.CreateDirectory(Path.Combine(_folder, "images")).FullName, "effect-at-t2.svg"), "old");
    }

    private void AssertNoResults(string reason)
    {
        var files = Files();
        Assert.Equal(["report.html", "report.md"], files.Keys.Order());
        Assert.Empty(Directory.GetFiles(Path.Combine(_folder, "images")));
        Assert.Contains("This report gives no results, because", files["report.md"], StringComparison.Ordinal);
        Assert.Contains(reason, files["report.md"], StringComparison.Ordinal);
        Assert.DoesNotContain("## Results", files["report.md"], StringComparison.Ordinal);
        Assert.DoesNotContain("percentage-point", files["report.md"], StringComparison.Ordinal);
    }

    private (Model Model, Posterior Fit, RunRecord Run) Fit(int chains, int draws)
    {
        var model = CrossoverModel.Create(_rows);
        var fit = model.Sample(new NutsOptions(47) { Chains = chains, Warmup = draws, Draws = draws, TargetAcceptance = 0.95 }, cancellationToken: TestContext.Current.CancellationToken);
        return (model, fit, RunRecord.Create("rli_data_long.csv", _rows, model, fit, quick: true, DateTimeOffset.UnixEpoch, seconds: 1));
    }

    private bool Write(Model model, Posterior fit, RunRecord run)
    {
        using var console = new ConsoleContentWriter(TextWriter.Null) { Files = SavedFiles.Never };
        return CrossoverReport.Write(_folder, _rows, model, fit, run, console);
    }

    private Dictionary<string, string> Files() => Directory.GetFiles(_folder).ToDictionary(f => Path.GetFileName(f), File.ReadAllText);
}
