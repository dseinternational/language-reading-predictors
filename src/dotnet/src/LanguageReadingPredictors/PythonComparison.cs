// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using System.Globalization;
using Axiotypic.Statistics.Bayesian;

namespace LanguageReadingPredictors;

/// <summary>One value from the saved Python fit beside the same value from this one.</summary>
/// <param name="Quantity">The name of the quantity.</param>
/// <param name="Statistic">The statistic, such as <c>median</c>.</param>
/// <param name="Python">The value from the Python fit.</param>
/// <param name="DotNet">The value from this fit.</param>
/// <param name="Error">The standard error of the difference that comes from using a finite number of draws.</param>
public sealed record ComparedValue(string Quantity, string Statistic, double Python, double DotNet, double Error)
{
    /// <summary>The difference in standard errors. Equal models give values that are mostly between -2 and 2.</summary>
    public double Score => (DotNet - Python) / Error;
}

/// <summary>Compares a fit with <c>python-reference.csv</c>, which holds the estimates of the saved Python fit.</summary>
public static class PythonComparison
{
    /// <summary>The number of draws in the saved Python fit, over all chains.</summary>
    private const double PythonDraws = 36_000;

    /// <summary>Compares every value in the file.</summary>
    public static IReadOnlyList<ComparedValue> Compare(DrawSet fit, string referencePath)
    {
        var lines = File.ReadAllLines(referencePath);
        var statistics = lines[0].Split(',')[1..];
        return [.. from line in lines.Skip(1)
                   let cells = line.Split(',')
                   from column in statistics.Zip(cells[1..])
                   where column.Second.Length > 0
                   select Compare(fit, cells[0], column.First, column.Second)];
    }

    private static ComparedValue Compare(DrawSet fit, string name, string statistic, string python)
    {
        var values = fit[name];
        var summary = values.Summary(0, 0.89);
        var (value, error) = statistic switch
        {
            "mean" => (summary.Mean, summary.MonteCarloStandardError),
            "sd" => Read(values.StandardDeviationPrecision()),
            "median" => Read(values.QuantilePrecision(0.5)),
            "lower50" => Read(values.QuantilePrecision(0.25)),
            "upper50" => Read(values.QuantilePrecision(0.75)),
            "lower89" => Read(values.QuantilePrecision(0.055)),
            "upper89" => Read(values.QuantilePrecision(0.945)),
            "above_zero" => Read(values.ProbabilityPrecision(v => v > 0)),
            _ => throw new InvalidDataException($"Unknown statistic {statistic}."),
        };

        // The file does not give the error of the Python value. The variance falls as the number of draws grows, so this scales
        // the variance of this fit. ArviZ rounded some values to 3 decimals.
        var ratio = fit.Chains * fit.Draws / PythonDraws;
        var rounding = python.Split('.').ElementAtOrDefault(1) is { Length: > 3 } ? 0 : 0.0005 / Math.Sqrt(3);
        return new ComparedValue(name, statistic, double.Parse(python, CultureInfo.InvariantCulture), value,
            Math.Sqrt((1 + ratio) * error * error + rounding * rounding));

        static (double, double) Read(MonteCarloPrecision precision) => (precision.Estimate, precision.MonteCarloStandardError);
    }
}
