// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Axiotypic.Numerics.Integration;
using Axiotypic.Statistics.Bayesian;
using Axiotypic.Statistics.Modeling;

namespace LanguageReadingPredictors;

/// <summary>
/// Model <c>lrp-rli-did-012</c>: whether each child reads at least one nonword at t1, t2 and t3. The groups can differ at each
/// time point, and each child has a level of their own. See <c>factories/did.py</c> for the Python version.
/// </summary>
/// <remarks>
/// The model also names every quantity that the report uses. So one definition serves the prior, the fit, the sampling checks
/// and the sensitivity check.
/// </remarks>
public static class CrossoverModel
{
    /// <summary>The name of the outcome.</summary>
    public const string Outcome = "above_zero";

    /// <summary>The parameters of the model apart from the level of each child.</summary>
    public static readonly string[] Parameters =
        ["alpha_offset", "beta_period_t2", "beta_period_t3", "arm_gap_t1", "tau_t2", "arm_gap_t3", "gamma_A", "sigma_child"];

    /// <summary>The gap between the groups at each time point, and the change from t2 to t3.</summary>
    public static readonly string[] Gaps = ["arm_gap_t1", "tau_t2", "arm_gap_t3", "delta_crossover"];

    /// <summary>Declares the model for the rows.</summary>
    public static Model Create(CrossoverRows rows)
    {
        var model = new Model();
        var alphaOffset = model.Parameter("alpha_offset", new Normal(0, 1.5));
        var periodT2 = model.Parameter("beta_period_t2", new Normal(0, 0.5));
        var periodT3 = model.Parameter("beta_period_t3", new Normal(0, 0.5));
        var gapT1 = model.Parameter("arm_gap_t1", new Normal(0, 0.3));
        var gapT2 = model.Parameter("tau_t2", new Normal(0, 0.5));
        var gapT3 = model.Parameter("arm_gap_t3", new Normal(0, 0.5));
        var ageSlope = model.Parameter("gamma_A", new Normal(0, 0.3));
        var childSd = model.Parameter("sigma_child", new HalfNormal(0.5));
        var childOffset = model.Parameter("u_child_raw", new Normal(0, 1), new Dimension("child", rows.ChildCount));

        var alpha = model.Deterministic("alpha", rows.Anchor + alphaOffset);
        model.Deterministic("delta_crossover", gapT2 - gapT3);

        double[] immediate = [.. rows.Immediate.Select(g => (double)g)];
        var gap = Functions.Concat(gapT1, gapT2, gapT3);
        var population = alpha + Functions.Concat(Expr.Zero, periodT2, periodT3)[rows.Wave] + ageSlope * rows.Age;
        var waiting = population + childSd * childOffset[rows.Child];
        var logOdds = waiting + gap[rows.Wave] * immediate;
        model.Observe(Outcome, new Binomial(Functions.Logistic(logOdds)), Response.Bernoulli(rows.AboveZero));

        DeclareProbabilities(model, rows, population, waiting, gap, childSd);
        return model;
    }

    /// <summary>
    /// Names the probabilities of a score above zero. Each one sets every child at a time point to one group and then to the
    /// other, and averages over the children, so the two groups have the same mix of children.
    /// </summary>
    private static void DeclareProbabilities(Model model, CrossoverRows rows, Expr population, Expr waiting, Expr gap, Expr childSd)
    {
        string[] gapNames = ["arm_gap_t1", "tau_t2", "arm_gap_t3"];
        var risk = new Expr[CrossoverRows.Waves];
        for (var wave = 0; wave < CrossoverRows.Waves; wave++)
        {
            var at = waiting[rows.RowsAt(wave)];
            var off = model.Deterministic($"t{wave + 1}_waitlist", Mean(at));
            var on = model.Deterministic($"t{wave + 1}_immediate", Mean(at + gap[wave]));
            risk[wave] = model.Deterministic($"{gapNames[wave]}_risk", on - off);

            // The trajectory of each group: the children of that group only, with a new child's level.
            model.Deterministic($"trajectory_t{wave + 1}_waitlist", MeanOfNewChildren(population[rows.RowsAt(wave, 0)], childSd));
            model.Deterministic($"trajectory_t{wave + 1}_immediate", MeanOfNewChildren(population[rows.RowsAt(wave, 1)] + gap[wave], childSd));
        }

        model.Deterministic("delta_crossover_risk", risk[1] - risk[2]);

        // The change again, for the children who have a score at both t2 and t3.
        var both = rows.Pairs(1, 2);
        var second = waiting[(int[])[.. both.Select(p => p.First)]];
        var third = waiting[(int[])[.. both.Select(p => p.Second)]];
        var secondGap = model.Deterministic("tau_t2_risk_common", Mean(second + gap[1]) - Mean(second));
        var thirdGap = model.Deterministic("arm_gap_t3_risk_common", Mean(third + gap[2]) - Mean(third));
        model.Deterministic("delta_crossover_risk_common", secondGap - thirdGap);

        var newChildren = population[rows.RowsAt(1)];
        var newOff = model.Deterministic("t2_waitlist_new_child", MeanOfNewChildren(newChildren, childSd));
        var newOn = model.Deterministic("t2_immediate_new_child", MeanOfNewChildren(newChildren + gap[1], childSd));
        model.Deterministic("tau_t2_risk_new_child", newOn - newOff);
    }

    private static Expr Mean(Expr logOdds) => Functions.Sum(Functions.Logistic(logOdds)) / logOdds.Length;

    /// <summary>Averages over the level of a child who was not in the study, with the 16-point rule that the Python version uses.</summary>
    private static Expr MeanOfNewChildren(Expr logOdds, Expr childSd)
    {
        var rule = GaussHermiteRule.Create(16);
        var total = Expr.Zero;
        for (var i = 0; i < rule.Nodes.Length; i++)
        {
            total += rule.Weights[i] * Mean(logOdds + rule.Nodes[i] * childSd);
        }

        return total;
    }
}
