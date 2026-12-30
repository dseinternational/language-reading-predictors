// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using System.Diagnostics;
using System.Text.Json;
using Axiotypic.Content;
using Axiotypic.Statistics.Bayesian;
using LanguageReadingPredictors;

string? output = null, compare = null, data = null;
bool quick = false, reportOnly = false;
for (var i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--output" when i + 1 < args.Length: output = args[++i]; break;
        case "--data" when i + 1 < args.Length: data = args[++i]; break;
        case "--compare" when i + 1 < args.Length: compare = args[++i]; break;
        case "--quick": quick = true; break;
        case "--report-only": reportOnly = true; break;
        default:
            Console.Error.WriteLine("""
                Fits lrp-rli-did-012 and writes its report.

                --output <folder>   Where to write. Use a folder for this report alone. The default is
                                    output/dotnet/lrp-rli-did-012, with -quick at the end for a quick run.
                --data <file>       The long-format data file. The default is data/rli_data_long.csv.
                --quick             Use 4 chains of 1,000 draws, to check a change to the program.
                --report-only       Write the report again from the saved draws. Add --quick for those of a quick run.
                --compare <file>    Compare the estimates with python-reference.csv.
                """);
            return 1;
    }
}

data ??= Path.Combine(RepositoryRoot(), "data", "rli_data_long.csv");
output ??= Path.Combine(RepositoryRoot(), "output", "dotnet", CrossoverReport.ModelId + (quick ? "-quick" : ""));
Directory.CreateDirectory(output);
string drawsPath = Path.Combine(output, "fit.axiotypic"), runPath = Path.Combine(output, "run.json");

Console.OutputEncoding = System.Text.Encoding.UTF8;
using var console = new ConsoleContentWriter(Console.Out) { Files = SavedFiles.Never };
var rows = CrossoverRows.Read(data);
var model = CrossoverModel.Create(rows);
Posterior fit;
RunRecord run;
if (reportOnly)
{
    run = JsonSerializer.Deserialize<RunRecord>(File.ReadAllText(runPath), RunRecord.Json)!;
    if (run.DataSha256 != RunRecord.HashFile(data) || run.RowSha256 != rows.Sha256)
    {
        throw new InvalidDataException("The saved draws are for other data. Fit the model again.");
    }

    using var saved = File.OpenRead(drawsPath);
    fit = ParameterDraws.Load<Posterior>(saved);
}
else
{
    var options = quick
        ? new NutsOptions(47) { Chains = 4, Warmup = 1000, Draws = 1000, TargetAcceptance = 0.95 }
        : new NutsOptions(47) { Chains = 6, Warmup = 6000, Draws = 6000, TargetAcceptance = 0.95 };
    var started = DateTimeOffset.UtcNow;
    var clock = Stopwatch.StartNew();
    fit = model.Sample(options);
    var seconds = clock.Elapsed.TotalSeconds;

    // Draws read back from a file cannot give the sensitivity to the priors or the log likelihood, so keep both now.
    run = RunRecord.Create(data, rows, model, fit, quick, started, seconds);
    fit = fit.WithLogLikelihoods(model.LogLikelihood(fit, CrossoverModel.Outcome));

    // Save the draws before the report, so that a fault in the report cannot lose them.
    using (var file = File.Create(drawsPath + ".tmp"))
    {
        fit.Save(file);
    }

    // Without run.json, --report-only stops. So an interruption here cannot pair these draws with the record of an older fit.
    File.WriteAllText(runPath + ".tmp", JsonSerializer.Serialize(run, RunRecord.Json) + "\n");
    File.Delete(runPath);
    File.Move(drawsPath + ".tmp", drawsPath, overwrite: true);
    File.Move(runPath + ".tmp", runPath);
}

var released = CrossoverReport.Write(output, rows, model, fit, run, console);
if (compare is not null && !released)
{
    console.WriteLine($"There is no comparison with the Python fit, because the report gives no results.");
}
else if (compare is not null)
{
    var values = PythonComparison.Compare(fit, compare);
    console.WriteHeading(2, $"Comparison with the saved Python fit");
    console.WriteLine($"{values.Count} values. The largest differences, in standard errors:");
    console.WriteTable(values.OrderByDescending(v => Math.Abs(v.Score)).Take(8), new("Quantity", v => v.Quantity), new("Statistic", v => v.Statistic),
        new("Python", v => v.Python) { Format = "F4" }, new(".NET", v => v.DotNet) { Format = "F4" }, new("Score", v => v.Score) { Format = "F1" });
}

console.WriteLine($"Report: {Path.GetFullPath(Path.Combine(output, "report.html"))}");
return released ? 0 : 2;

static string RepositoryRoot()
{
    for (var folder = new DirectoryInfo(Environment.CurrentDirectory); folder is not null; folder = folder.Parent)
    {
        if (File.Exists(Path.Combine(folder.FullName, "data", "rli_data_long.csv")))
        {
            return folder.FullName;
        }
    }

    throw new DirectoryNotFoundException("Run this inside the repository, or pass --data and --output.");
}
