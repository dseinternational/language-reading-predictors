// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using System.Security.Cryptography;
using System.Text;
using Axiotypic.DataFrames;
using Axiotypic.DataFrames.Csv;
using Axiotypic.DataFrames.Import;

namespace LanguageReadingPredictors;

/// <summary>
/// The rows that the nonword reading model fits: one per child at t1, t2 and t3. It follows the preparation in
/// <c>preprocessing.py</c>, so both languages fit the same rows in the same order.
/// </summary>
public sealed class CrossoverRows
{
    /// <summary>The number of time points in the fit. The data also has t4, which this model does not use.</summary>
    public const int Waves = 3;

    /// <summary>The highest score that the test allows, as <c>measures.py</c> records it.</summary>
    public const int HighestScore = 6;

    private CrossoverRows(string[] rowIds, int[] child, int childCount, int[] wave, int[] immediate, double[] age, int[] aboveZero)
    {
        RowIds = rowIds;
        Child = child;
        ChildCount = childCount;
        Wave = wave;
        Immediate = immediate;
        Age = age;
        AboveZero = aboveZero;
    }

    /// <summary>The identifier of each row, <c>subject|t1</c> to <c>subject|t3</c>, in order of time point and then subject.</summary>
    public string[] RowIds { get; }

    /// <summary>The index of the child in each row, in order of subject identifier.</summary>
    public int[] Child { get; }

    /// <summary>The number of children with at least one row.</summary>
    public int ChildCount { get; }

    /// <summary>The time point of each row: 0 for t1, 1 for t2 and 2 for t3.</summary>
    public int[] Wave { get; }

    /// <summary>1 for a child in the immediate-intervention group and 0 for a child on the waiting list.</summary>
    public int[] Immediate { get; }

    /// <summary>The age of the child at t1, less the mean and divided by the sample standard deviation.</summary>
    public double[] Age { get; }

    /// <summary>1 if the child read at least one nonword and 0 if not.</summary>
    public int[] AboveZero { get; }

    /// <summary>The number of rows.</summary>
    public int Count => RowIds.Length;

    /// <summary>
    /// The log odds of a score above zero at t1, over both groups. Adding one half to each count keeps it finite. The model
    /// centres its intercept here.
    /// </summary>
    public double Anchor
    {
        get
        {
            var t1 = RowsAt(0);
            var above = t1.Sum(i => AboveZero[i]);
            return Math.Log((above + 0.5) / (t1.Length - above + 0.5));
        }
    }

    /// <summary>The SHA-256 hash of the row identifiers, which the Python fit records as <c>analysis_row_sha256</c>.</summary>
    public string Sha256 => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join('\n', RowIds))));

    /// <summary>Returns the indexes of the rows at a time point, for one group or for both.</summary>
    public int[] RowsAt(int wave, int? immediate = null) =>
        [.. Enumerable.Range(0, Count).Where(i => Wave[i] == wave && (immediate is null || Immediate[i] == immediate))];

    /// <summary>Returns the rows of each child who has a score at both time points.</summary>
    public (int First, int Second)[] Pairs(int first, int second)
    {
        var later = RowsAt(second).ToDictionary(i => Child[i]);
        return [.. RowsAt(first).Where(i => later.ContainsKey(Child[i])).Select(i => (i, later[Child[i]]))];
    }

    /// <summary>Reads the long-format data file and prepares the rows.</summary>
    public static CrossoverRows Read(string path)
    {
        var subject = Col.Named<string>("subject_id");
        var time = Col.Named<int>("time");
        var group = Col.Named<double>("group");
        var age = Col.Named<double>("age");
        var score = Col.Named<double>("nonword");
        var schema = FrameSchema.Create(
            subject, time, group.NullAs(double.NaN), age.NullAs(double.NaN), score.NullAs(double.NaN));
        var options = CsvOptions.Invariant
            .WithMissingTokens(group, "").WithMissingTokens(age, "").WithMissingTokens(score, "");

        using var file = File.OpenRead(path);
        var frame = CsvFrames.ReadFrame(file, schema, options);
        var subjects = frame.Column(subject);
        var times = frame.Column(time);
        var groups = frame.Column(group);
        var ages = frame.Column(age);
        var scores = frame.Column(score);
        return Prepare(Enumerable.Range(0, frame.RowCount)
            .Select(i => new Assessment(subjects[i], times[i], groups[i], ages[i], scores[i])));
    }

    /// <summary>Prepares the rows. A missing group, age or score is <see cref="double.NaN"/>.</summary>
    /// <exception cref="InvalidDataException">A score is impossible, a group is unknown, or a child changes group.</exception>
    public static CrossoverRows Prepare(IEnumerable<Assessment> assessments)
    {
        assessments = [.. assessments];
        if (assessments.FirstOrDefault(a => a.Score is < 0 or > HighestScore || (!double.IsNaN(a.Score) && a.Score != Math.Floor(a.Score))) is { } wrong)
        {
            throw new InvalidDataException($"A score at t{wrong.Time} is {wrong.Score}. A score is a whole number from 0 to {HighestScore}.");
        }

        var moved = assessments.Where(a => !double.IsNaN(a.Group)).GroupBy(a => a.Subject).Count(c => c.Select(a => a.Group).Distinct().Count() > 1);
        if (moved > 0)
        {
            throw new InvalidDataException($"The group of {moved} of the children changes between time points. A child stays in one group.");
        }

        // A row without a score still counts here, because the child's age at t1 belongs in the mean below.
        Assessment[] known = [.. assessments
            .Where(a => !double.IsNaN(a.Group) && !double.IsNaN(a.Age))
            .OrderBy(a => a.Time).ThenBy(a => a.Subject, StringComparer.Ordinal)];
        var ageAtT1 = known.Where(a => a.Time == 1).ToDictionary(a => a.Subject, a => a.Age);
        var mean = ageAtT1.Values.Average();
        var sd = Math.Sqrt(ageAtT1.Values.Sum(a => (a - mean) * (a - mean)) / (ageAtT1.Count - 1));

        Assessment[] rows = [.. known.Where(a => a.Time <= Waves && !double.IsNaN(a.Score))];
        if (rows.FirstOrDefault(a => !ageAtT1.ContainsKey(a.Subject)) is { } lost)
        {
            throw new InvalidDataException($"A child with a score at t{lost.Time} has no age at t1.");
        }

        var index = rows.Select(a => a.Subject).Distinct().Order(StringComparer.Ordinal).Select((s, i) => (s, i)).ToDictionary(p => p.s, p => p.i);
        return new CrossoverRows(
            [.. rows.Select(a => $"{a.Subject}|t{a.Time}")],
            [.. rows.Select(a => index[a.Subject])],
            index.Count,
            [.. rows.Select(a => a.Time - 1)],
            // The file records the immediate group as 1 and the waiting list as 2.
            [.. rows.Select(a => a.Group switch { 1 => 1, 2 => 0, _ => throw new InvalidDataException($"Unknown group {a.Group}.") })],
            [.. rows.Select(a => (ageAtT1[a.Subject] - mean) / sd)],
            [.. rows.Select(a => a.Score > 0 ? 1 : 0)]);
    }
}

/// <summary>One child's nonword reading at one time point.</summary>
public sealed record Assessment(string Subject, int Time, double Group, double Age, double Score);
