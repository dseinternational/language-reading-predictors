// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Axiotypic.Statistics.Bayesian;
using Axiotypic.Statistics.Modeling;
using Xunit;

namespace LanguageReadingPredictors.Tests;

public sealed class ChecksTests
{
    [Theory]
    [InlineData(0.02, false)]
    [InlineData(0.6, true)]
    public void ByGroupAndTime_FlagsAnObservedShareOfZeroOnlyIfTheModelRarelyGivesIt(double chanceAtT1, bool flagged)
    {
        // Ten children in each group, none of them above zero at t1.
        var rows = CrossoverRows.Prepare(Enumerable.Range(0, 20).SelectMany(child => Enumerable.Range(1, 3)
            .Select(time => new Assessment($"{child:00}", time, 1 + child % 2, 60 + child + time, time == 1 ? 0 : child % 3))));
        double[] chance = [.. rows.Wave.Select(wave => wave == 0 ? chanceAtT1 : 0.6)];
        var model = new Model();
        model.Parameter("unused", new Normal(0, 1));
        model.Observe(CrossoverModel.Outcome, new Binomial(Expr.Zero + chance), Response.Bernoulli(rows.AboveZero));
        var token = TestContext.Current.CancellationToken;
        var prior = model.SamplePrior(draws: 2000, seed: 1, cancellationToken: token);
        var check = model.CheckPredictions(prior, CrossoverModel.Outcome, seed: 2, cancellationToken: token);

        var t1 = Checks.ByGroupAndTime(check, rows).Where(c => c.When == "t1").ToArray();

        Assert.Equal(2, t1.Length);
        Assert.All(t1, c => Assert.Equal((0.0, 1.0, flagged), (c.Observed, c.AtLeastObserved, c.Flagged)));
    }
}
