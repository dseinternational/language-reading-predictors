// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using System.Globalization;

namespace LanguageReadingPredictors;

/// <summary>Words for a posterior probability, with the limits that <c>METHODS.md</c> sets.</summary>
public static class Evidence
{
    /// <summary>Labels the probability of a named claim. The label says nothing about the size of an effect.</summary>
    public static string Label(double probability) => probability switch
    {
        < 0 or > 1 or double.NaN => throw new ArgumentOutOfRangeException(nameof(probability)),
        < 0.75 => "inconclusive",
        < 0.91 => "suggestive",
        < 0.97 => "moderate",
        < 0.99 => "strong",
        _ => "very strong",
    };

    /// <summary>Gives a probability as odds in whole numbers, such as <c>4:1</c>.</summary>
    public static string Odds(double probability)
    {
        var p = Math.Clamp(probability, 1e-9, 1 - 1e-9);
        var odds = p / (1 - p);
        return odds >= 1
            ? string.Create(CultureInfo.InvariantCulture, $"{odds:F0}:1")
            : string.Create(CultureInfo.InvariantCulture, $"1:{1 / odds:F0}");
    }

    /// <summary>
    /// Gives a probability as a percentage. A limited number of draws cannot show certainty, so it never gives 0% or 100%.
    /// </summary>
    public static string Percent(double probability)
    {
        var percent = 100 * probability;
        var text = Math.Round(percent) switch
        {
            >= 100 => Math.Min(percent, 99.9).ToString("F1", CultureInfo.InvariantCulture),
            <= 0 => Math.Max(percent, 0.1).ToString("F1", CultureInfo.InvariantCulture),
            _ => percent.ToString("F0", CultureInfo.InvariantCulture),
        };
        return text + "%";
    }

    /// <summary>Gives a probability with two decimals, or as <c>&gt;0.99</c> or <c>&lt;0.01</c> near the ends.</summary>
    public static string Decimal(double probability) => probability.ToString("F2", CultureInfo.InvariantCulture) switch
    {
        "1.00" => ">0.99",
        "0.00" => "<0.01",
        var text => text,
    };

    /// <summary>Says how a gap changed, for a sentence that goes on with the size of the change.</summary>
    public static string GapChange(double before, double after) =>
        before * after < 0 ? "changed direction, a move of"
        : Math.Abs(after) < Math.Abs(before) ? "narrowed by"
        : "widened by";

    /// <summary>
    /// Says what small changes to the prior and to the likelihood do to a quantity. The limit is 0.05, as in
    /// <c>release/robustness.py</c>.
    /// </summary>
    public static PriorInfluence Influence(double prior, double likelihood) =>
        prior >= 0.05 && likelihood >= 0.05 ? PriorInfluence.PriorAndLikelihood
        : prior > 0.05 ? PriorInfluence.PriorOnly
        : PriorInfluence.None;
}

/// <summary>What moves an estimate when the prior or the likelihood changes a little.</summary>
public enum PriorInfluence
{
    /// <summary>The prior does not move it.</summary>
    None,

    /// <summary>Both the prior and the likelihood move it.</summary>
    PriorAndLikelihood,

    /// <summary>The prior moves it and the likelihood does not.</summary>
    PriorOnly,

    /// <summary>The scores are not reliable, so nothing is known.</summary>
    Unknown,
}
