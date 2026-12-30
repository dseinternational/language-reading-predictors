// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Xunit;

namespace LanguageReadingPredictors.Tests;

public sealed class CrossoverRowsTests
{
    [Fact]
    public void Read_GivesTheRowsOfThePythonFit()
    {
        var rows = CrossoverRows.Read("rli_data_long.csv");

        // The Python fit records these in config.json. The hash covers the identifier of every row, in order.
        Assert.Equal("b296e60b16a1bfd0b345ecc104c99bacc680376f3bdeb481a423118f3b748e12", rows.Sha256);
        Assert.Equal(-0.9231636111619171, rows.Anchor, 14);
        Assert.Equal(155, rows.Count);
        Assert.Equal(53, rows.ChildCount);
        Assert.Equal([23, 27, 25, 28, 25, 27],
            Enumerable.Range(0, 3).SelectMany(wave => new[] { rows.RowsAt(wave, 0).Length, rows.RowsAt(wave, 1).Length }));
        Assert.Equal(52, rows.Pairs(1, 2).Length);
    }

    [Fact]
    public void Prepare_StandardisesAgeOverChildrenWithoutAScore()
    {
        var rows = CrossoverRows.Prepare(
        [
            new("b", 1, 2, 80, 3), new("a", 1, 1, 60, 0), new("a", 2, 1, 65, 1),
            new("c", 1, 1, 100, double.NaN), new("c", 3, 1, 110, 2), new("a", 4, 1, 75, 6),
        ]);

        Assert.Equal(["a|t1", "b|t1", "a|t2", "c|t3"], rows.RowIds);
        Assert.Equal([0, 1, 0, 2], rows.Child);
        Assert.Equal([1, 0, 1, 1], rows.Immediate);
        Assert.Equal([0, 1, 1, 1], rows.AboveZero);

        // The ages at t1 are 60, 80 and 100, so the mean is 80 and the sample standard deviation is 20.
        Assert.Equal([-1, 0, -1, 1], rows.Age);
    }

    [Fact]
    public void Prepare_DropsAnAssessmentWithoutAGroupOrAge()
    {
        var rows = CrossoverRows.Prepare(
            [new("a", 1, 1, 60, 1), new("b", 1, 2, 70, 1), new("c", 1, double.NaN, 80, 1), new("a", 2, 1, double.NaN, 1)]);

        Assert.Equal(["a|t1", "b|t1"], rows.RowIds);
    }

    [Fact]
    public void Prepare_RejectsAChildWhoChangesGroup() =>
        Assert.Throws<InvalidDataException>(() => CrossoverRows.Prepare([new("a", 1, 1, 60, 1), new("b", 1, 2, 70, 1), new("a", 2, 2, 65, 1)]));

    [Theory]
    [InlineData(-9)]
    [InlineData(0.5)]
    [InlineData(7)]
    [InlineData(double.PositiveInfinity)]
    public void Prepare_RejectsAnImpossibleScore(double score) =>
        Assert.Throws<InvalidDataException>(() => CrossoverRows.Prepare([new("a", 1, 1, 60, score), new("b", 1, 2, 70, 1)]));

    [Fact]
    public void Prepare_RejectsAnUnknownGroup() =>
        Assert.Throws<InvalidDataException>(() => CrossoverRows.Prepare([new("a", 1, 1, 60, 1), new("b", 1, 3, 70, 1)]));
}
