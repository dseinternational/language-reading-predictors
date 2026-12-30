// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using System.Globalization;
using System.Text.Json;
using Axiotypic.Content;
using Axiotypic.Statistics.Bayesian;
using Axiotypic.Statistics.Bayesian.Plot;

namespace LanguageReadingPredictors;

/// <summary>
/// Checks a fit of <see cref="CrossoverModel"/> and reports it to the console, HTML, Markdown and data files. If a sampling
/// check fails, or the prior and not the scores drives the effect, it says so and gives no results.
/// </summary>
public static class CrossoverReport
{
    /// <summary>The identifier of the model in the catalogue.</summary>
    public const string ModelId = "lrp-rli-did-012";

    private const string Measure = "nonword reading";

    /// <summary>The files that hold results. A report without results must not leave old ones behind.</summary>
    private static readonly string[] _resultFiles = ["quantities.csv", "predictive_checks.csv", "key_findings.json"];

    /// <summary>Writes the report and the data files to the folder. Returns whether the report gives results.</summary>
    public static bool Write(string folder, CrossoverRows rows, Model model, Posterior fit, RunRecord run, ContentWriter console)
    {
        foreach (var file in _resultFiles)
        {
            File.Delete(Path.Combine(folder, file));
        }

        // The report has the sections in this order. The code below fills them in the order in which it can.
        var report = new RunReport("LRP-RLI-DID-012: who reads any nonwords, by group and time", console);
        var opening = report.Section("");
        var findings = report.Section("Key findings");
        var guide = report.Section("");
        var about = report.Section("Model");
        var priors = report.Section("Priors");
        var results = report.Section("Results");
        var fitChecks = report.Section("Does the model describe the data?");
        var technical = report.Section("Technical checks");

        WriteOpening(opening, run);
        var problem = WriteSampling(opening, technical, fit, run)
            ? PriorProblem(run.EffectPrior!)
            : "a sampling check failed. See the technical checks at the end.";
        WriteModel(about, rows);
        if (problem is null)
        {
            string[] names = [.. fit.Variables.Where(v => v.Length == 1).Select(v => v.Name)];
            var quantities = names.ToDictionary(n => n, n => Quantity.Of(fit, n));

            WritePriors(priors, rows, model, fit, run.AllPriors);

            var loo = fit.LogLikelihood(CrossoverModel.Outcome).Loo();
            WriteResults(results, rows, model, fit, quantities, loo);

            var predictive = model.CheckPredictions(fit, CrossoverModel.Outcome, seed: run.Seed + 1);
            var cells = Checks.ByGroupAndTime(predictive, rows);
            var within = Checks.WithinChild(predictive, rows);
            WriteFitChecks(fitChecks, cells, within);
            WriteTechnical(technical, fit, loo);

            var sentences = Findings(quantities, run.EffectPrior!);
            foreach (var sentence in sentences)
            {
                findings.WriteBlock(new ParagraphBlock(Markdown(sentence.Text)));
            }

            WriteGuide(guide);
            WriteFiles(folder, quantities.Values, [.. cells, .. within], sentences, run.EffectPrior!);
        }
        else
        {
            findings.WriteBlock(new CalloutBlock(CalloutKind.Warning, $"This report gives no results, because {problem}"));
        }

        WriteReproducibility(technical, run);
        report.Save(folder);
        return problem is null;
    }

    /// <summary>
    /// Says why the prior stops the report from giving results, if it does. <c>release/robustness.py</c> has the same rule. It
    /// also accepts a set of fits with other priors as evidence, which this program does not make.
    /// </summary>
    private static string? PriorProblem(PriorSensitivity effect) => effect.Influence switch
    {
        PriorInfluence.PriorOnly => string.Create(CultureInfo.InvariantCulture,
            $"small changes to the prior move the effect at t2 (sensitivity {effect.Prior:F3}) and small changes to the likelihood do not (sensitivity {effect.Likelihood:F3}, below the limit of 0.05). Fits with other priors are needed to show whether the direction of the effect depends on the prior."),
        PriorInfluence.Unknown => "the check of how far the prior moves the effect at t2 was not reliable.",
        _ => null,
    };

    private static void WriteOpening(ReportSection section, RunRecord run)
    {
        section.WriteBlock(new CalloutBlock(CalloutKind.Note,
            $"Drafted by a LLM-based AI tool (Claude Code/Opus 5.6). Some of the text comes from the Quarto report of this model, which was drafted and edited with LLM-based AI tools."));
        section.WriteBlock(new CalloutBlock(CalloutKind.Warning,
            $"Preliminary model output. Results may change with new data or a revised model."));
        if (run.Quick)
        {
            section.WriteBlock(new CalloutBlock(CalloutKind.Warning,
                $"This was a quick run, to check the program. Do not cite its numbers. Run it again without --quick first."));
        }
    }

    private static void WriteGuide(ReportSection section) => section.Details("How to read this report", details =>
        details.WriteBlock(new ListBlock(ListKind.Bulleted,
            RichText.Strong("Median and intervals.") + " The model gives a range of plausible values for each quantity. Half of the probability is below the median. The 50% and 89% intervals hold the middle 50% and 89%. These levels are conventions, not tests.",
            RichText.Strong("Percentage points.") + " If 30% of one group and 36% of the other score above zero, the difference is 6 percentage points.",
            RichText.Strong("Log odds.") + " The model adds up its terms on this scale. A probability of 50% has log odds of 0.",
            RichText.Strong("Smallest difference that matters.") + " This is 10 percentage points in either direction. It was chosen after the first results were seen.",
            RichText.Strong("Cause and association.") + " The t2 comparison is between groups formed at random. Terms such as age describe associations.",
            RichText.Strong("Sampling checks.") + " They ask whether the calculation was reliable. They do not show that the model is right.",
            RichText.Link("METHODS.md", new Uri("https://github.com/dseinternational/language-reading-predictors/blob/main/METHODS.md")) + " explains the methods and defines the terms.")));

    private static void WriteModel(ReportSection section, CrossoverRows rows)
    {
        section.Paragraph($"The model estimates the gap in {Measure} between the immediate-intervention group and the waiting list at t1, t2 and t3. The outcome is whether the child scored above zero. It includes children who already did so at t1.");
        section.Paragraph($"The fit uses {rows.Count} scores from {rows.ChildCount} children:");
        section.WriteTable(Enumerable.Range(0, CrossoverRows.Waves).Select(wave => (
                Time: $"t{wave + 1}", Waiting: rows.RowsAt(wave, 0), Immediate: rows.RowsAt(wave, 1))),
            new("Time point", r => r.Time),
            new("Waiting list: children", r => r.Waiting.Length) { Alignment = CellAlignment.End },
            new("above zero", r => r.Waiting.Sum(i => rows.AboveZero[i])) { Alignment = CellAlignment.End },
            new("Immediate: children", r => r.Immediate.Length) { Alignment = CellAlignment.End },
            new("above zero", r => r.Immediate.Sum(i => rows.AboveZero[i])) { Alignment = CellAlignment.End });

        section.Paragraph($"For child c at time point t:");
        section.Equation(
            @"\operatorname{logit} \Pr(y_{ct} > 0) = \alpha + \beta_t + \gamma_A\, a_c + \sigma_{\text{child}}\, u_c + \delta_t\, G_c",
            "<math display=\"block\"><mrow><mi>logit</mi><mspace width=\"0.2em\"/><mi>Pr</mi><mo>(</mo><msub><mi>y</mi><mrow><mi>c</mi><mi>t</mi></mrow></msub><mo>&gt;</mo><mn>0</mn><mo>)</mo><mo>=</mo><mi>α</mi><mo>+</mo><msub><mi>β</mi><mi>t</mi></msub><mo>+</mo><msub><mi>γ</mi><mi>A</mi></msub><msub><mi>a</mi><mi>c</mi></msub><mo>+</mo><msub><mi>σ</mi><mtext>child</mtext></msub><msub><mi>u</mi><mi>c</mi></msub><mo>+</mo><msub><mi>δ</mi><mi>t</mi></msub><msub><mi>G</mi><mi>c</mi></msub></mrow></math>",
            "logit Pr(y[c,t] > 0) = alpha + beta[t] + gamma_A a[c] + sigma_child u[c] + delta[t] G[c]");
        section.WriteBlock(new ListBlock(ListKind.Bulleted,
            "α is the level at t1 and β is the change since then, with β = 0 at t1.",
            "a is the child's age at t1, in standard deviations from the mean.",
            "u is the child's own level, which is the same at every time point.",
            "G is 1 in the immediate group and 0 on the waiting list. So δ is the gap between the groups: arm_gap_t1, tau_t2 and arm_gap_t3."));
        section.Paragraph($"The waiting list had not started the intervention at t2, so tau_t2 compares children who had it with children who had not. By t3 both groups had it, so arm_gap_t3 compares an early start with a later one. The change from t2 to t3 does not show whether the waiting list caught up because of the intervention.");
    }

    private static void WritePriors(ReportSection section, CrossoverRows rows, Model model, Posterior fit, IReadOnlyList<PriorSensitivity> sensitivity)
    {
        section.Paragraph($"A prior says which values are plausible before the model sees the scores.");
        section.WriteTable(
            new (string Parameter, string Prior, string Role, string Reason)[]
            {
                ("alpha_offset", "Normal(0, 1.5)", "Level", "Wide, around the log odds of a score above zero at t1 in both groups together. That centre comes from the scores that the model then fits."),
                ("beta_period_t2, beta_period_t3", "Normal(0, 0.5)", "Association", "Change with age, schooling and time since t1."),
                ("arm_gap_t1", "Normal(0, 0.3)", "Balance check", "The groups were formed at random, so a large gap before the intervention is unlikely."),
                ("tau_t2", "Normal(0, 0.5)", "Effect", "The only comparison between children with and without the intervention."),
                ("arm_gap_t3", "Normal(0, 0.5)", "Schedule", "An early start against a later one: about 40 weeks of intervention against about 20."),
                ("gamma_A", "Normal(0, 0.3)", "Association", "Older children may be more likely to score above zero."),
                ("sigma_child", "HalfNormal(0.5)", "Spread", "How much children differ from each other."),
                ("u_child_raw", "Normal(0, 1)", "Child level", "One for each child. Multiplying it by sigma_child gives the child's own level."),
            },
            new("Parameter", r => r.Parameter), new("Prior", r => r.Prior), new("Role", r => r.Role), new("Reason", r => r.Reason));

        var prior = model.SamplePrior(draws: 20_000, seed: 101);
        var implied = Quantity.Of(prior, "tau_t2_risk");
        section.WriteHeading(3, $"What the priors imply");
        section.Paragraph($"Before the scores, the priors give an effect at t2 with a median of {Points(implied.Median)} percentage points. The 50% interval is {Points(implied.Lower50)} to {Points(implied.Upper50)} and the 89% interval is {Points(implied.Lower89)} to {Points(implied.Upper89)}. So they allow a large effect in either direction and favour neither.");
        var simulated = Checks.ByGroupAndTime(model.CheckPredictions(prior, CrossoverModel.Outcome, seed: 102), rows);
        section.Paragraph($"The figure compares scores simulated from the priors with the real ones. This check says little about the average level, because the prior for that level uses the t1 scores.");
        section.Figure("Observed scores and samples simulated from the priors",
            Inside(simulated), Figures.CheckByGroup(simulated));

        section.WriteHeading(3, $"What the scores add");
        section.Paragraph($"Where the posterior is much narrower than the prior, the scores were informative. Where the two are alike, the estimate comes mostly from the prior.");
        section.Figure("Prior and posterior of each parameter", "Two density curves for each of the eight parameters.", Figures.PriorAndPosterior(prior, fit));

        section.Details("How much do small changes to the priors matter?", details =>
        {
            details.Paragraph($"Each score says how far the posterior moves if all the priors, or the likelihood, become slightly stronger or weaker. A score of 0.05 or more is worth a closer look.");
            details.WriteTable(sensitivity, new("Parameter", s => s.Parameter), new("Priors", s => s.Prior) { Format = "F3" },
                new("Likelihood", s => s.Likelihood) { Format = "F3" }, new("Moved by", s => Influence(s)));
        });
    }

    private static void WriteResults(ReportSection section, CrossoverRows rows, Model model, Posterior fit, Dictionary<string, Quantity> quantities, PredictiveScore loo)
    {
        Gap[] gaps =
        [
            Row("arm_gap_t1", "Gap at t1", "Balance before the intervention"),
            Row("tau_t2", "Gap at t2", "Effect of the intervention so far"),
            Row("arm_gap_t3", "Gap at t3", "Early start against later start"),
            Row("delta_crossover", "Gap at t2 less gap at t3", "Change, whatever its cause"),
        ];
        Gap Row(string name, string label, string meaning) => new(name, label, meaning, quantities[$"{name}_risk"], quantities[name]);

        section.Paragraph($"A gap above zero favours the immediate group. The first table gives the difference in the chance of a score above zero, in percentage points. It sets every child at a time point to one group and then to the other, so both groups have the same mix of children.");
        section.WriteTable(gaps, new("Quantity", g => g.Label), new("Meaning", g => g.Meaning),
            Number<Gap>("Median", g => Points(g.Risk.Median)),
            Number<Gap>("50% interval", g => $"{Points(g.Risk.Lower50)} to {Points(g.Risk.Upper50)}"),
            Number<Gap>("89% interval", g => $"{Points(g.Risk.Lower89)} to {Points(g.Risk.Upper89)}"),
            Number<Gap>("P(above 0)", g => $"{Evidence.Decimal(g.Risk.AboveZero)} ({Evidence.Odds(g.Risk.AboveZero)})"));
        section.Figure("Gap between the groups", "The median and intervals of the gap at t1, t2 and t3, and of the change from t2 to t3.",
            Figures.Gaps([.. gaps.Select(g => (g.Label, g.Risk))]));

        section.Paragraph($"The same quantities as log odds, which is the scale of the priors:");
        section.WriteTable(gaps, new("Parameter", g => g.Name),
            Number<Gap>("Median", g => LogOdds(g.LogOdds.Median)),
            Number<Gap>("50% interval", g => $"{LogOdds(g.LogOdds.Lower50)} to {LogOdds(g.LogOdds.Upper50)}"),
            Number<Gap>("89% interval", g => $"{LogOdds(g.LogOdds.Lower89)} to {LogOdds(g.LogOdds.Upper89)}"),
            Number<Gap>("P(above 0)", g => Evidence.Decimal(g.LogOdds.AboveZero)));

        var common = quantities["delta_crossover_risk_common"];
        section.Paragraph($"Not quite the same children have scores at t2 and at t3. For the {rows.Pairs(1, 2).Length} children with both, the gap at t2 less the gap at t3 is {Points(common.Median)} percentage points (89% interval {Points(common.Lower89)} to {Points(common.Upper89)}).");

        section.WriteHeading(3, $"The chance of a score above zero at t2");
        Quantity waiting = quantities["t2_waitlist_new_child"], immediate = quantities["t2_immediate_new_child"], effect = quantities["tau_t2_risk_new_child"];
        section.Paragraph($"For a new child like those in the study, the model gives a chance of {Evidence.Percent(waiting.Median)} on the waiting list (89% interval {Evidence.Percent(waiting.Lower89)} to {Evidence.Percent(waiting.Upper89)}) and {Evidence.Percent(immediate.Median)} in the immediate group ({Evidence.Percent(immediate.Lower89)} to {Evidence.Percent(immediate.Upper89)}). The difference is {Points(effect.Median)} percentage points ({Points(effect.Lower89)} to {Points(effect.Upper89)}).");
        section.Figure("Chance of a score above zero at t2", "Two density curves, one for each group.", Figures.SharesAtT2(fit));

        var draws = fit["tau_t2_risk"];
        var benefit = draws.Probability(v => v >= Figures.SmallestDifference);
        var harm = draws.Probability(v => v <= -Figures.SmallestDifference);
        section.Paragraph($"The smallest difference that matters here is 10 percentage points. The probability of a benefit at least that large is {Evidence.Percent(benefit)}. The probability of a harm that large is {Evidence.Percent(harm)}. That leaves {Evidence.Percent(1 - benefit - harm)} for a smaller difference in either direction.");
        section.Figure("Effect at t2", "The density of the effect. Lines mark a difference of 10 percentage points in each direction.", Figures.Effect(fit));

        section.WriteHeading(3, $"Change over time");
        Quantity t2 = quantities["tau_t2_risk"], change = quantities["delta_crossover_risk"];
        section.Paragraph($"The lines are the model's estimate for children like those in each group, with an 89% band. The dots are the observed shares. The probability that the immediate group is ahead at t2 is {Evidence.Decimal(t2.AboveZero)} ({Evidence.Odds(t2.AboveZero)}). The probability that its lead is smaller at t3 than at t2 is {Evidence.Decimal(change.AboveZero)} ({Evidence.Odds(change.AboveZero)}), which does not say why.");
        section.Figure("Scores above zero over time", "One line for each group from t1 to t3, with its 89% band and the observed shares.",
            Figures.Trajectories([.. Trajectory("waitlist")], [.. Trajectory("immediate")], rows));

        section.Details("Twelve children", details =>
        {
            details.Paragraph($"Each panel is one child. The dots show whether the child scored above zero (100) or not (0). The bars are the 89% interval for that child's chance. Children whose scores the model finds hard to predict come first, if there are any, and the others are chosen at random.");
            var chance = model.PredictExpectedResponse(fit)[CrossoverModel.Outcome];
            details.Figure("Model and scores for twelve children", "Twelve small panels, one for each child.", Figures.Children(ChooseChildren(rows, loo), chance, rows));
        });

        IEnumerable<Quantity> Trajectory(string group) => Enumerable.Range(1, 3).Select(t => quantities[$"trajectory_t{t}_{group}"]);
    }

    private static void WriteFitChecks(ReportSection section, IReadOnlyList<PredictiveComparison> cells, IReadOnlyList<PredictiveComparison> within)
    {
        section.Paragraph($"A good model can produce scores like the real ones. These checks simulate the scores of every child many times and compare them with the observed scores.");
        section.Figure("Observed scores and samples simulated from the fit", Inside(cells), Figures.CheckByGroup(cells));
        section.Paragraph($"The last column is the probability that a simulated sample has a value at least as high as the observed one. A value close to 0 or 1 would suggest a problem. The limits are 0.025 and 0.975, with samples equal to the observed value counted as half.");
        section.WriteTable(cells, Columns(percent: true));

        section.WriteHeading(3, $"Changes within each child");
        section.Paragraph($"The model must also describe how the scores of one child go together. The change is 1 for a child who moves above zero, −1 for a child who moves back and 0 otherwise.");
        section.WriteTable(within, Columns(percent: false));

        var flagged = cells.Concat(within).Where(c => c.Flagged).ToArray();
        if (flagged.Length == 0)
        {
            section.Paragraph($"None of these values suggests a problem. With so few children, the checks could miss one.");
        }
        else
        {
            var list = string.Join("; ", flagged.Select(f => $"{f.Statistic.ToLowerInvariant()}, {f.When}, {f.Group.ToLowerInvariant()}"));
            section.Paragraph($"{flagged.Length} of the {cells.Count + within.Count} values suggest a problem: {list}. Read the results with this in mind.");
        }

        static ContentColumn<PredictiveComparison>[] Columns(bool percent)
        {
            string Show(double value) => percent ? Percent(value) : value.ToString("0.00;−0.00;0.00", CultureInfo.InvariantCulture);
            return
            [
                new("Statistic", c => c.Statistic), new("When", c => c.When), new("Group", c => c.Group),
                Number<PredictiveComparison>("Children", c => c.Children.ToString(CultureInfo.InvariantCulture)),
                Number<PredictiveComparison>("Observed", c => Show(c.Observed)),
                Number<PredictiveComparison>("Simulated median", c => Show(c.Median)),
                Number<PredictiveComparison>("Simulated 89% interval", c => $"{Show(c.Lower89)} to {Show(c.Upper89)}"),
                Number<PredictiveComparison>("P(at least observed)", c => c.AtLeastObserved.ToString("F3", CultureInfo.InvariantCulture)),
            ];
        }
    }

    private static bool WriteSampling(ReportSection opening, ReportSection technical, Posterior fit, RunRecord run)
    {
        var check = fit.CheckSampling(Checks.Limits(fit.Chains));
        var all = fit.Summary(0.89);
        var rHat = all.Max(s => s.RankNormalizedRHat);
        var size = all.Min(s => Math.Min(s.BulkEffectiveSampleSize, s.TailEffectiveSampleSize));
        var energy = Enumerable.Range(0, fit.Chains).Min(fit.Ebfmi);
        var line = string.Create(CultureInfo.InvariantCulture,
            $"{fit.Divergences} divergent transitions, a largest R-hat of {rHat:F4}, a smallest effective sample size of {size:N0} and a smallest BFMI of {energy:F2}");
        opening.WriteBlock(new CalloutBlock(check.Passed ? CalloutKind.Note : CalloutKind.Warning,
            $"{(check.Passed ? "Every sampling check passed" : "A sampling check failed")}: {line}."));
        technical.Paragraph($"The sampler ran {run.Chains} chains of {run.Draws:N0} draws, after {run.Warmup:N0} steps of warm-up. The limits are no divergent transitions, R-hat up to 1.01, an effective sample size of at least 400 and a BFMI of at least 0.3. The checks cover every parameter and every quantity in this report.");
        technical.Write(check);
        return check.Passed;
    }

    private static void WriteTechnical(ReportSection section, Posterior fit, PredictiveScore loo)
    {
        section.WriteHeading(3, $"Parameters");
        section.WriteTable(fit.Keep(CrossoverModel.Parameters).Summary(0.89), new("Parameter", s => s.Name),
            new("Mean", s => s.Mean) { Format = "0.000;−0.000;0.000" }, new("SD", s => s.StandardDeviation) { Format = "F3" },
            new("Error of the mean", s => s.MonteCarloStandardError) { Format = "F4" }, new("Bulk sample size", s => s.BulkEffectiveSampleSize) { Format = "N0" },
            new("Tail sample size", s => s.TailEffectiveSampleSize) { Format = "N0" }, new("R-hat", s => s.RankNormalizedRHat) { Format = "F4" });
        section.Details("Rank plot", details =>
        {
            details.Paragraph($"Each line is one chain of one parameter. It compares the draws of that chain with the draws of all the chains. If the chains agree, the lines stay close to the diagonal. For one parameter, about 5% of runs cross the dashed limits by chance.");
            var ranks = BayesPlots.Rank(fit.Quantities.Where(q => CrossoverModel.Parameters.Contains(q.Name)));
            details.Figure("Ranks of the draws in each chain", description: null, ranks.WithTitle(""));
        });

        section.WriteHeading(3, $"Prediction of scores left out");
        var worst = loo.Pointwise.Max(p => p.ParetoK ?? 0);
        section.Paragraph($"This estimates how well the model predicts one score from all the others. It is for comparison with other models of the same scores. The expected log predictive density is {loo.Elpd:0.0;−0.0;0.0} (standard error {loo.StandardError:F1}), with {loo.EffectiveParameters:F1} effective parameters. The largest Pareto k is {worst:F2}{(worst <= 0.7 ? ", which is below the limit of 0.7, so the estimate is reliable" : ", which is above the limit of 0.7, so the estimate is not reliable")}.");
    }

    private static void WriteReproducibility(ReportSection section, RunRecord run)
    {
        section.WriteHeading(3, $"Reproducibility");
        section.Paragraph($"Fitted on {run.Started:d MMMM yyyy} in {run.SamplingSeconds:F1} seconds with Axiotypic {run.Axiotypic} on {run.Runtime} ({run.Platform}). Seed {run.Seed}, target acceptance {run.TargetAcceptance}. Data {RichText.Code(run.DataFile)}, SHA-256 {RichText.Code(run.DataSha256[..12])}. Fitted rows, SHA-256 {RichText.Code(run.RowSha256[..12])}.");
    }

    /// <summary>The findings, with the wording of <c>findings/did.py</c>.</summary>
    private static Finding[] Findings(Dictionary<string, Quantity> quantities, PriorSensitivity sensitivity)
    {
        Quantity effect = quantities["tau_t2_risk"], change = quantities["delta_crossover_risk_common"];
        var move = Evidence.GapChange(quantities["tau_t2_risk_common"].Median, quantities["arm_gap_t3_risk_common"].Median);
        var up = effect.AboveZero >= 0.5;
        var favoured = up ? effect.AboveZero : 1 - effect.AboveZero;
        var findings = new List<Finding>
        {
            new("headline", $"Best estimate: at t2, the randomised comparison, being in the immediate-intervention group was associated with a **{Points(effect.Median, "0")} percentage-point** contrast in the chance of scoring above zero on {Measure} compared with the waiting list (89% credible range {Points(effect.Lower89, "0")} to {Points(effect.Upper89, "0")})."),
            new("confidence", $"There is a {Evidence.Percent(favoured)} probability that the true effect is {(up ? "positive" : "negative")}: {Evidence.Label(favoured)} evidence that the intervention {(up ? "raises" : "lowers")} the chance of being off the floor at t2."),
        };
        if (sensitivity.Influence == PriorInfluence.PriorAndLikelihood)
        {
            findings.Add(new("robustness", "Small changes to the prior and to the likelihood both move this estimate. This does not show the direction of the prior's influence, a lower bound on the effect or a stable sign. Read the estimate with its uncertainty."));
        }

        findings.Add(new("causal", "The t2 comparison is randomised. To read it as cause and effect, assume that whether a child has a score and an age does not depend jointly on their group and on how they would have scored. The t1 gap checks the balance at the start. The t3 gap also compares randomly assigned groups, but both had been taught by then. So it compares an earlier start with a later one, and is not the effect of being taught at all."));
        findings.Add(new("highlight", $"After the waiting-list children started the intervention, the gap between the groups {move} about {(100 * Math.Abs(change.Median)).ToString("F1", CultureInfo.InvariantCulture)} percentage points. This does not show why. A shorter time in the intervention, ordinary development, the ceiling of the test and the different material that each group was taught cannot be separated here."));
        return [.. findings];
    }

    private static void WriteFiles(string folder, IEnumerable<Quantity> quantities, IReadOnlyList<PredictiveComparison> checks, Finding[] findings, PriorSensitivity effect)
    {
        WriteCsv(Path.Combine(folder, "quantities.csv"), "quantity,median,lower50,upper50,lower89,upper89,above_zero,mean,sd",
            quantities.Select(q => (object[])[q.Name, q.Median, q.Lower50, q.Upper50, q.Lower89, q.Upper89, q.AboveZero, q.Mean, q.StandardDeviation]));
        WriteCsv(Path.Combine(folder, "predictive_checks.csv"), "statistic,when,group,children,observed,simulated_median,simulated_lower89,simulated_upper89,p_at_least_observed,flagged",
            checks.Select(c => (object[])[c.Statistic, c.When, c.Group, c.Children, c.Observed, c.Median, c.Lower89, c.Upper89, c.AtLeastObserved, c.Flagged]));
        File.WriteAllText(Path.Combine(folder, "key_findings.json"), JsonSerializer.Serialize(new
        {
            ModelId,
            Sentences = findings,
            PriorSensitivity = effect.Prior,
            LikelihoodSensitivity = effect.Likelihood,
            PriorInfluence = effect.Influence,
        }, RunRecord.Json) + "\n");
    }

    private static void WriteCsv(string path, string header, IEnumerable<object[]> rows) =>
        File.WriteAllText(path, header + "\n" + string.Concat(rows.Select(r => string.Join(',', r.Select(v => Convert.ToString(v, CultureInfo.InvariantCulture))) + "\n")));

    /// <summary>Chooses twelve children: any whose scores are hard to predict, and then others at random.</summary>
    private static int[] ChooseChildren(CrossoverRows rows, PredictiveScore loo)
    {
        var hard = loo.Pointwise.Where(p => p.ParetoK > 0.7).OrderByDescending(p => p.ParetoK).Select(p => rows.Child[p.Unit]);
        int[] others = [.. Enumerable.Range(0, rows.ChildCount)];
        new Random(47).Shuffle(others);
        return [.. hard.Concat(others).Distinct().Take(12)];
    }

    private static RichText Markdown(string text)
    {
        var parts = text.Split("**");
        return parts.Select((part, i) => i % 2 == 1 ? RichText.Strong(part) : RichText.FromString(part)).Aggregate((a, b) => a + b);
    }

    private static string Influence(PriorSensitivity sensitivity) => sensitivity.Influence switch
    {
        PriorInfluence.PriorAndLikelihood => "Priors and likelihood",
        PriorInfluence.PriorOnly => "Priors",
        PriorInfluence.Unknown => "Not reliable",
        _ => "",
    };

    private static ContentColumn<T> Number<T>(string heading, Func<T, string> text) => new(heading, text) { Alignment = CellAlignment.End };

    private static string Points(double difference, string digits = "0.0") =>
        (100 * difference).ToString($"+{digits};−{digits};{digits}", CultureInfo.InvariantCulture);

    private static string Inside(IReadOnlyList<PredictiveComparison> checks) =>
        $"An interval and a dot for each group at each time point. The observed share is inside the interval in {checks.Count(c => c.Observed >= c.Lower89 && c.Observed <= c.Upper89)} of {checks.Count}.";

    private static string Percent(double share) => (100 * share).ToString("F0", CultureInfo.InvariantCulture) + "%";

    private static string LogOdds(double value) => value.ToString("+0.00;−0.00;0.00", CultureInfo.InvariantCulture);

    private sealed record Finding(string Kind, string Text);

    private sealed record Gap(string Name, string Label, string Meaning, Quantity Risk, Quantity LogOdds);
}
