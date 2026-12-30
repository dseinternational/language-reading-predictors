// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using System.Numerics.Tensors;
using Axiotypic;
using Axiotypic.Drawing;
using Axiotypic.Plot;
using Axiotypic.Statistics;
using Axiotypic.Statistics.Bayesian;

namespace LanguageReadingPredictors;

/// <summary>The figures of the report. Shares and differences are in percent and percentage points.</summary>
public static class Figures
{
    private static readonly Rgba32 _waiting = new(0, 114, 178, 255);
    private static readonly Rgba32 _immediate = new(213, 94, 0, 255);
    private static readonly Rgba32 _grey = new(130, 130, 130, 255);

    /// <summary>The smallest difference that matters, as a probability. <c>ROPE_DELTA_PROB</c> in <c>measures.py</c> sets it.</summary>
    public const double SmallestDifference = 0.10;

    /// <summary>The density of each parameter before and after the data.</summary>
    public static Figure PriorAndPosterior(PriorDraws prior, Posterior fit)
    {
        Panel?[] panels = [.. CrossoverModel.Parameters.Select(name =>
        {
            var lower = name == "sigma_child" ? 0 : double.NegativeInfinity;
            var before = Density(prior[name].Draws(), 1, lower);
            var after = Density(fit[name].Draws(), 1, lower);
            return Plots.Line(before.X, before.Y).ReplaceColour(_grey, "Prior")
                .Add(Mark.Line(Column.Copy(after.X), Column.Copy(after.Y)).WithColor(_waiting).WithTitle("Posterior"))
                .WithX(Axis.Linear().WithTitle(name)).WithY(Axis.Linear().WithTitle("Density"));
        })];
        return Figure.Grid(4, 2, panels).WithSharedLegend();
    }

    /// <summary>The gap between the groups at each time point, with the 50% and 89% intervals.</summary>
    public static Figure Gaps(IReadOnlyList<(string Label, Quantity Gap)> gaps)
    {
        // The first gap belongs at the top, and a category axis starts at the bottom.
        (string Label, Quantity Gap)[] rows = [.. gaps.Reverse()];
        string[] labels = [.. rows.Select(r => r.Label)];
        const string intervals = "50% interval (thick) and 89% interval (thin)"; // Layers with one title share a line style.
        return Figure.Single(Panel.Create(
                Mark.RuleX(0.0).WithColor(_grey),
                Mark.RangeX(labels, Percent(rows.Select(r => r.Gap.Lower89)), Percent(rows.Select(r => r.Gap.Upper89)), caps: false)
                    .WithColor(_waiting).WithLineWidth(1.5).WithTitle(intervals),
                Mark.RangeX(labels, Percent(rows.Select(r => r.Gap.Lower50)), Percent(rows.Select(r => r.Gap.Upper50)), caps: false)
                    .WithColor(_waiting).WithLineWidth(5).WithTitle(intervals),
                Mark.Points(Column.Copy(Percent(rows.Select(r => r.Gap.Median))), Column.Copy(labels)).WithColor(_immediate).WithTitle("Median"))
            .WithX(Axis.Linear().WithTitle("Immediate group less waiting list (percentage points)")).WithY(Axis.Category()));
    }

    /// <summary>The share above zero at t2 if every child were in one group, and then in the other.</summary>
    public static Figure SharesAtT2(Posterior fit)
    {
        var waiting = Density(fit["t2_waitlist_new_child"].Draws(), 100, 0);
        var immediate = Density(fit["t2_immediate_new_child"].Draws(), 100, 0);
        return Figure.Single(Plots.Line(waiting.X, waiting.Y).ReplaceColour(_waiting, "Waiting list")
            .Add(Mark.Line(Column.Copy(immediate.X), Column.Copy(immediate.Y)).WithColor(_immediate).WithTitle("Immediate"))
            .WithX(Axis.Linear().WithTitle("Chance of a score above zero at t2 (%)")).WithY(Axis.Linear().WithTitle("Density")));
    }

    /// <summary>The effect at t2, with lines at the smallest difference that matters in each direction.</summary>
    public static Figure Effect(Posterior fit)
    {
        var effect = Density(fit["tau_t2_risk"].Draws(), 100, double.NegativeInfinity);
        return Figure.Single(Panel.Create(Mark.Area(effect.X, effect.Y, 0.0).WithColor(_waiting).WithOpacity(0.4))
            .Add(Mark.RuleX(0.0).WithColor(_grey))
            .Add(Mark.RuleX(-100 * SmallestDifference).WithColor(_immediate).WithTitle("Smallest difference that matters"))
            .Add(Mark.RuleX(100 * SmallestDifference).WithColor(_immediate).WithTitle("Smallest difference that matters"))
            .WithX(Axis.Linear().WithTitle("Effect at t2 (percentage points)")).WithY(Axis.Linear().WithTitle("Density")));
    }

    /// <summary>The share above zero in each group at each time point: the model as a line and band, and the data as dots.</summary>
    public static Figure Trajectories(IReadOnlyList<Quantity> waiting, IReadOnlyList<Quantity> immediate, CrossoverRows rows)
    {
        double[] time = [1, 2, 3];
        var layers = new List<Layer>();
        foreach (var (group, quantities, colour) in new[] { (0, waiting, _waiting), (1, immediate, _immediate) })
        {
            double[] observed = [.. Enumerable.Range(0, 3).Select(w => 100 * rows.RowsAt(w, group).Average(i => rows.AboveZero[i]))];
            layers.Add(Mark.Band(time, Percent(quantities.Select(q => q.Lower89)), Percent(quantities.Select(q => q.Upper89))).WithColor(colour).WithOpacity(0.18));
            layers.Add(Mark.Line(Column.Copy(time), Column.Copy(Percent(quantities.Select(q => q.Median)))).WithColor(colour).WithTitle(Checks.GroupName(group)));
            layers.Add(Mark.Points(Column.Copy(time), Column.Copy(observed)).WithColor(colour).WithTitle(Checks.GroupName(group)));
        }

        return Figure.Single(Panel.Create([.. layers])
            // A line needs a numeric axis, and version 0.26.0 cannot label its ticks t1, t2 and t3.
            .WithX(Axis.Linear().WithTitle("Time point (1 is t1)")).WithY(Axis.Linear().WithTitle("Scored above zero (%)")));
    }

    /// <summary>The observed share above zero in each group at each time point, and the range that the model simulates.</summary>
    public static Figure CheckByGroup(IReadOnlyList<PredictiveComparison> cells)
    {
        string[] labels = [.. cells.Select(c => $"{c.When} {c.Group.ToLowerInvariant()}")];
        return Figure.Single(Panel.Create(
                Mark.RangeY(labels, Percent(cells.Select(c => c.Lower89)), Percent(cells.Select(c => c.Upper89)), caps: true)
                    .WithColor(_waiting).WithTitle("89% of simulated samples"),
                Mark.Points(Column.Copy(labels), Column.Copy(Percent(cells.Select(c => c.Observed)))).WithColor(_immediate).WithTitle("Observed"))
            .WithX(Axis.Category()).WithY(Axis.Linear().WithTitle("Scored above zero (%)")));
    }

    /// <summary>The chance that the model gives each of twelve children at each time point, beside what the child did.</summary>
    public static Figure Children(IReadOnlyList<int> children, VariableDraws chance, CrossoverRows rows)
    {
        Panel?[] panels = [.. children.Select((child, position) =>
        {
            int[] at = [.. Enumerable.Range(0, rows.Count).Where(i => rows.Child[i] == child)];
            string[] time = [.. at.Select(i => $"t{rows.Wave[i] + 1}")];
            return Panel.Create(
                    Mark.RangeY(time, Percent(at.Select(i => chance.Quantile(0.055, i))), Percent(at.Select(i => chance.Quantile(0.945, i))), caps: false)
                        .WithColor(_waiting).WithLineWidth(4).WithOpacity(0.4).WithTitle("Model, 89% interval"),
                    Mark.Points(Column.Copy(time), Column.Copy([.. at.Select(i => 100.0 * rows.AboveZero[i])])).WithColor(_immediate).WithTitle("Observed"))
                .WithX(Axis.Category().WithTitle($"Child {position + 1}")).WithY(Axis.Linear(new Range<double>(-5, 105)));
        })];
        return Figure.Grid(3, 4, panels).WithSharedLegend();
    }

    private static double[] Percent(IEnumerable<double> shares) => [.. shares.Select(s => 100 * s)];

    private static (double[] X, double[] Y) Density(double[] draws, double scale, double lower)
    {
        double[] scaled = [.. draws.Select(d => scale * d)];
        var curve = KernelDensity.Estimate(new ReadOnlyTensorSpan<double>(scaled), new KernelDensityOptions { Lower = lower });
        return (curve.Points.ToArray(), curve.Heights.ToArray());
    }

    private static Panel ReplaceColour(this Panel line, Rgba32 colour, string title) =>
        Panel.Create(line.Layers[0].WithColor(colour).WithTitle(title));
}
