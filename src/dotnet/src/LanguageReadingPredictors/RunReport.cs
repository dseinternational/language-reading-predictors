// Copyright (c) 2026 Down Syndrome Education International and contributors
// SPDX-License-Identifier: AGPL-3.0-or-later

using Axiotypic.Content;
using Axiotypic.Plot;

namespace LanguageReadingPredictors;

/// <summary>
/// Collects the sections of a report while a model runs. The console shows each part as soon as it is ready. At the end,
/// <see cref="Save"/> writes the same parts to HTML and Markdown, in the order in which the sections were created.
/// </summary>
public sealed class RunReport(string title, ContentWriter console)
{
    private readonly List<ReportSection> _sections = [];
    private ReportSection? _shown;

    /// <summary>Adds a section at the end of the report. A section that stays empty does not appear.</summary>
    public ReportSection Section(string heading)
    {
        var section = new ReportSection(heading, Show);
        _sections.Add(section);
        return section;
    }

    /// <summary>
    /// Writes <c>report.html</c>, <c>report.md</c> and the figures in <c>images</c>, and removes the figures of an earlier report.
    /// A failure while it writes leaves the last complete files in place.
    /// </summary>
    public void Save(string folder)
    {
        foreach (var section in _sections)
        {
            section.Dispose(); // Ends any open paragraph.
        }

        string html = Path.Combine(folder, "report.html"), markdown = Path.Combine(folder, "report.md");
        string images = Path.Combine(folder, "images"), newImages = images + ".tmp";
        if (Directory.Exists(newImages))
        {
            Directory.Delete(newImages, recursive: true);
        }

        Write(html,
            output => new HtmlContentWriter(output) { CloseOutput = true, Page = new HtmlPage(title) { Language = "en-GB" } });
        Write(markdown,
            output => new MarkdownContentWriter(output) { CloseOutput = true, Images = new ImageFolder(newImages, "images") });

        // A report without results must not keep the figures of an earlier one.
        if (Directory.Exists(images))
        {
            foreach (var old in Directory.GetFiles(images, "*.svg"))
            {
                File.Delete(old);
            }
        }

        if (Directory.Exists(newImages))
        {
            Directory.CreateDirectory(images);
            foreach (var image in Directory.GetFiles(newImages))
            {
                File.Move(image, Path.Combine(images, Path.GetFileName(image)), overwrite: true);
            }

            Directory.Delete(newImages);
        }

        File.Move(html + ".tmp", html, overwrite: true);
        File.Move(markdown + ".tmp", markdown, overwrite: true);
    }

    private void Write(string path, Func<StreamWriter, ContentWriter> create)
    {
        using var document = create(new StreamWriter(path + ".tmp") { NewLine = "\n" });
        document.WriteHeading(1, title);
        foreach (var section in _sections.Where(s => s.Blocks.Count > 0))
        {
            if (section.Heading.Length > 0)
            {
                document.WriteHeading(2, section.Heading);
            }

            foreach (var block in section.Blocks)
            {
                document.WriteBlock(block);
            }
        }
    }

    private void Show(ReportSection section, Block block)
    {
        // The code can return to a section after it has written others. The console then needs the heading again.
        if (section != _shown && section.Heading.Length > 0)
        {
            console.WriteHeading(2, section.Blocks.Count > 1 ? $"{section.Heading} (continued)" : section.Heading);
        }

        _shown = section;
        console.WriteBlock(block);
    }
}

/// <summary>One section of a <see cref="RunReport"/>. It keeps what is written to it and shows it on the console.</summary>
/// <param name="heading">The heading, or an empty string.</param>
/// <param name="show">Shows a block that the section has just added.</param>
public sealed class ReportSection(string heading, Action<ReportSection, Block> show) : ContentWriter(TextWriter.Null, null)
{
    /// <summary>The heading, or an empty string for text before the first heading.</summary>
    public string Heading => heading;

    /// <summary>What has been written so far.</summary>
    public List<Block> Blocks { get; } = [];

    /// <summary>Writes a whole paragraph. Text from <see cref="ContentWriter.WriteLine(string?)"/> waits for the next part instead.</summary>
    public void Paragraph(FormattableString text) => WriteBlock(new ParagraphBlock(Options.Format(text)));

    /// <summary>Writes a figure with a title and a description for readers who cannot see it.</summary>
    /// <remarks>The title goes in the caption only. A title on the figure itself would appear twice, in the image and below it.</remarks>
    /// <param name="title">The caption.</param>
    /// <param name="description">What the figure shows, for a reader who cannot see it. If it is null, the figure describes itself.</param>
    /// <param name="figure">The figure, without a title.</param>
    public void Figure(string title, string? description, Figure figure)
    {
        var image = (ImageBlock)(description is null ? figure : figure.WithDescription(description)).ToContent(Options).Blocks[0];
        WriteBlock(new ImageBlock(image.Description, image.Source) { Title = title, Data = image.Data });
    }

    /// <summary>Writes an equation: TeX for Markdown, MathML for HTML and plain text for the console.</summary>
    public void Equation(string tex, string mathMl, string text) =>
        WriteBlock(new RawBlock("text/markdown", $"$$\n{tex}\n$$",
            RichContent.Create(new RawBlock("text/html", mathMl,
                RichContent.Create(new ParagraphBlock(RichText.FromString(text)))))));

    /// <summary>Writes a part that the reader opens with a click. The console shows it in full, under its title.</summary>
    public void Details(string summary, Action<ReportSection> body)
    {
        Html($"<details>\n<summary>{System.Net.WebUtility.HtmlEncode(summary)}</summary>\n",
            RichContent.Create(new HeadingBlock(3, RichText.FromString(summary))));
        body(this);
        Html("</details>", RichContent.Empty);

        void Html(string markup, RichContent onConsole) => WriteBlock(new RawBlock("text/html", markup,
            RichContent.Create(new RawBlock("text/markdown", markup, onConsole))));
    }

    /// <inheritdoc/>
    protected override void WriteCore(Block block)
    {
        Blocks.Add(block);
        show(this, block);
    }
}
