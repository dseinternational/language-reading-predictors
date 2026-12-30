// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Axiotypic.Statistics.Bayesian;

namespace LanguageReadingPredictors;

/// <summary>
/// One quantity, summarised as <c>METHODS.md</c> asks: the median, the inner 50% interval, the outer 89% interval and the
/// probability that it is above zero.
/// </summary>
public sealed record Quantity(
    string Name, double Median, double Lower50, double Upper50, double Lower89, double Upper89,
    double AboveZero, double Mean, double StandardDeviation)
{
    /// <summary>Summarises the draws of a named quantity.</summary>
    public static Quantity Of(DrawSet draws, string name)
    {
        var values = draws[name];
        var summary = values.Summary(0, 0.89);
        return new Quantity(name, values.Quantile(0.5), values.Quantile(0.25), values.Quantile(0.75),
            values.Quantile(0.055), values.Quantile(0.945), values.Probability(v => v > 0), summary.Mean, summary.StandardDeviation);
    }
}
