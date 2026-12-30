// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Xunit;

namespace LanguageReadingPredictors.Tests;

public sealed class EvidenceTests
{
    [Theory]
    [InlineData(0.749, "inconclusive")]
    [InlineData(0.75, "suggestive")]
    [InlineData(0.91, "moderate")]
    [InlineData(0.97, "strong")]
    [InlineData(0.99, "very strong")]
    public void Label_PutsALimitInTheHigherBand(double probability, string expected) =>
        Assert.Equal(expected, Evidence.Label(probability));

    [Theory]
    [InlineData(0.5, "1:1")]
    [InlineData(0.95, "19:1")]
    [InlineData(0.25, "1:3")]
    public void Odds_AreInWholeNumbers(double probability, string expected) => Assert.Equal(expected, Evidence.Odds(probability));

    [Theory]
    [InlineData(0.784, "78%")]
    [InlineData(0.998, "99.8%")]
    [InlineData(1, "99.9%")]
    [InlineData(0.003, "0.3%")]
    [InlineData(0, "0.1%")]
    public void Percent_NeverShowsCertainty(double probability, string expected) => Assert.Equal(expected, Evidence.Percent(probability));

    [Theory]
    [InlineData(0.784, "0.78")]
    [InlineData(0.998, ">0.99")]
    [InlineData(0, "<0.01")]
    public void Decimal_NeverShowsCertainty(double probability, string expected) => Assert.Equal(expected, Evidence.Decimal(probability));

    [Theory]
    [InlineData(5, 2, "narrowed by")]
    [InlineData(-5, -2, "narrowed by")]
    [InlineData(-5, -10, "widened by")]
    [InlineData(3, -2, "changed direction, a move of")]
    public void GapChange_ComparesTheSizeOfTheGaps(double before, double after, string expected) =>
        Assert.Equal(expected, Evidence.GapChange(before, after));

    [Theory]
    [InlineData(0.04, 0.9, PriorInfluence.None)]
    [InlineData(0.05, 0.05, PriorInfluence.PriorAndLikelihood)]
    [InlineData(0.06, 0.04, PriorInfluence.PriorOnly)]
    public void Influence_UsesTheLimitsOfThePythonVersion(double prior, double likelihood, PriorInfluence expected) =>
        Assert.Equal(expected, Evidence.Influence(prior, likelihood));
}
