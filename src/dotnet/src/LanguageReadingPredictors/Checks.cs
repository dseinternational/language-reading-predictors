// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Axiotypic.Statistics.Bayesian;

namespace LanguageReadingPredictors;

/// <summary>One statistic of the observed scores beside the same statistic of scores that the model simulates.</summary>
public sealed record PredictiveComparison(
    string Statistic, string When, string Group, int Children, double Observed,
    double Median, double Lower89, double Upper89, double AtLeastObserved, bool Flagged);

/// <summary>Checks the simulated scores against the observed scores, as <c>did_cell_ppc</c> and <c>did_within_child_ppc</c> do.</summary>
public static class Checks
{
    /// <summary>The limits that a fit must meet before the report shows results. <c>METHODS.md</c> sets them.</summary>
    public static SamplingCheckOptions Limits(int chains) =>
        new(maxRHat: 1.01, minEssPerChain: (int)Math.Ceiling(400.0 / chains), minEbfmi: 0.3);

    /// <summary>The share of children with a score above zero, for each group at each time point.</summary>
    public static IReadOnlyList<PredictiveComparison> ByGroupAndTime(PredictiveCheck check, CrossoverRows rows) =>
        [.. from wave in Enumerable.Range(0, CrossoverRows.Waves)
            from immediate in new[] { 0, 1 }
            let at = rows.RowsAt(wave, immediate)
            select Compare(check, "Share above zero", $"t{wave + 1}", GroupName(immediate), at.Length, scores => at.Average(i => scores[i]))];

    /// <summary>The changes within each child, and the correlation between time points.</summary>
    public static IReadOnlyList<PredictiveComparison> WithinChild(PredictiveCheck check, CrossoverRows rows)
    {
        var results = new List<PredictiveComparison>();
        foreach (var (first, second) in new[] { (0, 1), (1, 2), (0, 2) })
        {
            var when = $"t{first + 1} to t{second + 1}";
            var pairs = rows.Pairs(first, second);
            results.Add(Compare(check, "SD of the change", when, "Both", pairs.Length, scores => ChangeSd(scores, pairs)));
            results.Add(Compare(check, "Correlation", when, "Both", pairs.Length, scores => Correlation(scores, pairs)));
            foreach (var immediate in new[] { 0, 1 })
            {
                var group = pairs.Where(p => rows.Immediate[p.First] == immediate).ToArray();
                results.Add(Compare(check, "Mean change", when, GroupName(immediate), group.Length,
                    scores => group.Average(p => scores[p.Second] - scores[p.First])));
            }
        }

        return results;
    }

    /// <summary>The name of a group in tables and figures.</summary>
    public static string GroupName(int immediate) => immediate == 1 ? "Immediate" : "Waiting list";

    private static PredictiveComparison Compare(PredictiveCheck check, string name, string when, string group, int children, Func<double[], double> statistic)
    {
        var result = check.Statistic(scores => statistic(scores.ToArray()));
        var tail = result.AtLeastObserved;

        // Half of the ties count here. If all of them did, an observed share of 0 would always be flagged.
        var middle = (tail + result.AboveObserved) / 2;
        return new PredictiveComparison(name, when, group, children, result.Observed, result.Replicated.Quantile(0.5),
            result.Replicated.Quantile(0.055), result.Replicated.Quantile(0.945), tail, middle is <= 0.025 or >= 0.975);
    }

    private static double ChangeSd(double[] scores, (int First, int Second)[] pairs)
    {
        double[] change = [.. pairs.Select(p => scores[p.Second] - scores[p.First])];
        var mean = change.Average();
        return Math.Sqrt(change.Sum(c => (c - mean) * (c - mean)) / (change.Length - 1));
    }

    private static double Correlation(double[] scores, (int First, int Second)[] pairs)
    {
        double meanFirst = pairs.Average(p => scores[p.First]), meanSecond = pairs.Average(p => scores[p.Second]);
        double product = 0, first = 0, second = 0;
        foreach (var (i, j) in pairs)
        {
            double a = scores[i] - meanFirst, b = scores[j] - meanSecond;
            product += a * b;
            first += a * a;
            second += b * b;
        }

        // A simulation where every child has the same score has no correlation to report.
        return first * second > 0 ? product / Math.Sqrt(first * second) : 0;
    }
}
