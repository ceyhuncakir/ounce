//! Drawing the dashboard. Reads the [`App`]; the only things written back
//! are layout facts that key handling needs (page sizes, clamped offsets).

use ounce::{Status, flatten};
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Widget};

use super::app::{App, Focus, Grid, Input, Tab};
use crate::chart::{self, Chart, XAxis, bars, heatmap, sparkline};
use crate::fmt;
use crate::glyphs::Glyphs;
use crate::series;
use crate::style::{self, Align, Cell, Table};

const DIM: Style = Style::new().fg(Color::DarkGray);
const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);
const PLAIN_TEXT: style::Style = style::Style { color: false };

fn status_mark(status: Status, glyphs: &Glyphs) -> (&'static str, Style) {
    match status {
        Status::Running => (glyphs.running, Style::new().fg(Color::Green)),
        Status::Finished => (glyphs.finished, Style::new().fg(Color::Gray)),
        Status::Failed => (glyphs.failed, Style::new().fg(Color::Red)),
        Status::Crashed => (glyphs.crashed, Style::new().fg(Color::Red)),
        Status::Interrupted => (glyphs.interrupted, Style::new().fg(Color::Yellow)),
        Status::Stopped => (glyphs.stopped, Style::new().fg(Color::Yellow)),
    }
}

/// A frame with a title, drawn in the current style.
fn framed<'a>(glyphs: &Glyphs, focused: bool) -> Block<'a> {
    Block::bordered()
        .border_set(glyphs.border)
        .border_style(border(focused))
}

fn border(focused: bool) -> Style {
    if focused {
        Style::new().fg(Color::Cyan)
    } else {
        DIM
    }
}

/// A dim message in the middle of an area.
fn hint(buf: &mut Buffer, area: Rect, lines: &[&str]) {
    if area.height == 0 {
        return;
    }
    let top = area.y + area.height.saturating_sub(lines.len() as u16) / 2;
    for (i, text) in lines.iter().enumerate() {
        let y = top + i as u16;
        if y >= area.bottom() {
            break;
        }
        let x = area.x + area.width.saturating_sub(style::width(text) as u16) / 2;
        buf.set_stringn(x, y, text, area.width as usize, DIM);
    }
}

pub(crate) fn draw(frame: &mut Frame, app: &mut App) {
    let area = frame.area();
    let buf = frame.buffer_mut();
    if area.width < 40 || area.height < 10 {
        hint(buf, area, &["ounce needs a larger window"]);
        return;
    }
    let [header, body, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(0),
        Constraint::Length(1),
    ])
    .areas(area);
    draw_header(buf, header, app);

    // Wide terminals show the run list beside the main pane; narrow ones
    // show whichever has the focus.
    let list_width = match area.width {
        110.. => 38,
        80..110 => 32,
        _ => 0,
    };
    let (runs_area, main_area) = if list_width > 0 {
        let [runs, main] =
            Layout::horizontal([Constraint::Length(list_width), Constraint::Min(0)]).areas(body);
        (runs, main)
    } else if app.focus == Focus::Runs {
        (body, Rect::default())
    } else {
        (Rect::default(), body)
    };
    if runs_area.width > 0 {
        draw_runs(buf, runs_area, app);
    }
    if main_area.width > 0 {
        draw_main(buf, main_area, app);
    }
    draw_footer(buf, footer, app);
    if app.help {
        draw_help(buf, area, app);
    }
}

fn draw_header(buf: &mut Buffer, area: Rect, app: &App) {
    let sep = app.look.glyphs().sep;
    let running = app
        .runs()
        .filter(|r| r.status_at(app.now) == Status::Running)
        .count();
    let mut left = vec![Span::styled(
        " ounce ",
        Style::new()
            .fg(Color::Black)
            .bg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )];
    match &app.mirror {
        // A copy of a store on another machine: say whose, and how fresh.
        Some(mirror) => {
            left.push(Span::styled(format!(" {}", mirror.source), DIM));
            let problem = app
                .sync_problem
                .as_ref()
                .and_then(|p| p.lock().unwrap_or_else(|e| e.into_inner()).clone());
            match problem {
                Some(problem) => left.push(Span::styled(
                    format!("{sep}sync failed: {problem}"),
                    Style::new().fg(Color::Red),
                )),
                None => left.push(Span::styled(
                    format!("{sep}synced {}", fmt::ago(app.now, mirror.synced)),
                    DIM,
                )),
            }
        }
        None => left.push(Span::styled(
            format!(" {}", app.store().root().display()),
            DIM,
        )),
    }
    let left = Line::from(left);
    buf.set_line(area.x, area.y, &left, area.width);
    let total = app.total_runs();
    let mut right = vec![Span::styled(
        format!("{total} run{}", if total == 1 { "" } else { "s" }),
        DIM,
    )];
    if running > 0 {
        right.push(Span::styled(sep, DIM));
        right.push(Span::styled(
            format!("{running} running"),
            Style::new().fg(Color::Green),
        ));
    }
    right.push(Span::styled(format!("{sep}{} ", fmt::clock(app.now)), DIM));
    let right = Line::from(right);
    let width = right.width() as u16;
    if width + 20 < area.width {
        buf.set_line(area.right() - width, area.y, &right, width);
    }
}

fn draw_runs(buf: &mut Buffer, area: Rect, app: &mut App) {
    let glyphs = app.look.glyphs();
    let focused = app.focus == Focus::Runs;
    let count = app.runs().len();
    let title = if app.run_filter.is_empty() && app.input != Some(Input::Runs) {
        format!(" Runs ({count}) ")
    } else {
        format!(
            " Runs ({count} of {}) /{} ",
            app.total_runs(),
            app.run_filter
        )
    };
    let block = framed(glyphs, focused).title(title);
    let inner = block.inner(area);
    block.render(area, buf);
    app.runs_page = inner.height.max(1) as usize;
    if count == 0 {
        if app.total_runs() == 0 {
            hint(
                buf,
                inner,
                &[
                    "no runs yet",
                    "",
                    "start one with",
                    "ounce.init(project=...)",
                ],
            );
        } else {
            hint(buf, inner, &["no run matches the filter"]);
        }
        return;
    }

    let height = inner.height as usize;
    let offset = app
        .cursor
        .saturating_sub(height / 2)
        .min(count.saturating_sub(height));
    let step_width = 6usize;
    let name_width = (inner.width as usize).saturating_sub(3 + step_width + 1);
    for (row, (index, run)) in app.runs().enumerate().skip(offset).take(height).enumerate() {
        let y = inner.y + row as u16;
        let status = run.status_at(app.now);
        let (mark, mark_style) = status_mark(status, glyphs);
        let marker = match app.color_of(&run.meta.id) {
            Some(color) => Span::styled(glyphs.pin, Style::new().fg(chart::color(color))),
            None => Span::raw(" "),
        };
        let name = glyphs.truncate(&run.meta.name, name_width);
        let pad = name_width.saturating_sub(style::width(&name));
        let step = run
            .last_step()
            .map(|s| fmt::compact(s as f64))
            .unwrap_or_else(|| "-".into());
        let is_cursor = index == app.cursor;
        let name_style = match (is_cursor, status) {
            (true, _) => BOLD,
            (false, Status::Running) => Style::new(),
            (false, _) => Style::new().fg(Color::Gray),
        };
        let line = Line::from(vec![
            marker,
            Span::styled(mark, mark_style),
            Span::raw(" "),
            Span::styled(name, name_style),
            Span::raw(" ".repeat(pad + 1)),
            Span::styled(format!("{step:>step_width$}"), DIM),
        ]);
        buf.set_line(inner.x, y, &line, inner.width);
        if is_cursor {
            let highlight = if focused {
                Style::new().bg(Color::DarkGray).fg(Color::White)
            } else {
                Style::new().add_modifier(Modifier::UNDERLINED)
            };
            // Leave the colour marker alone so it stays recognisable.
            buf.set_style(Rect::new(inner.x + 1, y, inner.width - 1, 1), highlight);
        }
    }
}

fn draw_main(buf: &mut Buffer, area: Rect, app: &mut App) {
    let glyphs = app.look.glyphs();
    let focused = app.focus == Focus::Main;
    let roomy = area.width >= 78;
    let mut tabs = vec![Span::raw(" ")];
    for (i, tab) in Tab::ALL.iter().enumerate() {
        let active = *tab == app.tab;
        let label = if active || roomy {
            format!("{} {}", i + 1, tab.title())
        } else {
            format!("{}", i + 1)
        };
        tabs.push(if active {
            Span::styled(
                label,
                Style::new()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            )
        } else {
            Span::styled(label, DIM)
        });
        tabs.push(Span::raw("  "));
    }
    let mut block = framed(glyphs, focused).title(Line::from(tabs));
    if let Some(run) = app.current() {
        let status = run.status_at(app.now);
        let (mark, mark_style) = status_mark(status, glyphs);
        let name = glyphs.truncate(&run.meta.name, (area.width as usize / 3).max(8));
        block = block.title_bottom(
            Line::from(vec![
                Span::raw(" "),
                Span::styled(mark, mark_style),
                Span::styled(format!(" {name} "), BOLD),
                Span::styled(
                    format!(
                        "{}{sep}{}{sep}{}{} ",
                        status,
                        fmt::duration(run.runtime_at(app.now)),
                        run.last_step()
                            .map(|s| format!("step {}", fmt::count(s)))
                            .unwrap_or_else(|| "no steps".into()),
                        // How far along, and how long still, when known.
                        match (run.progress(), run.eta_at(app.now)) {
                            (Some(share), Some(left)) => format!(
                                "{sep}{}{sep}{} left",
                                fmt::percent(share),
                                fmt::duration(left),
                                sep = glyphs.sep
                            ),
                            (Some(share), None) => format!("{}{}", glyphs.sep, fmt::percent(share)),
                            _ => String::new(),
                        },
                        sep = glyphs.sep,
                    ),
                    DIM,
                ),
            ])
            .right_aligned(),
        );
    }
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width < 10 || inner.height < 3 {
        return;
    }
    if app.current().is_none() {
        hint(buf, inner, &["select a run"]);
        return;
    }
    match app.tab {
        Tab::Charts | Tab::System => draw_charts(buf, inner, app),
        Tab::Overview => {
            let lines = overview_lines(app, inner.width as usize);
            draw_scrolling(buf, inner, app, lines, false);
        }
        Tab::Events => {
            let lines = event_lines(app);
            if lines.is_empty() {
                hint(
                    buf,
                    inner,
                    &["no events", "", "record one with run.event(\"message\")"],
                );
            } else {
                draw_scrolling(buf, inner, app, lines, true);
            }
        }
        Tab::Output => {
            let lines = output_lines(app);
            if lines.is_empty() {
                hint(
                    buf,
                    inner,
                    &["no output", "", "what the program prints shows up here"],
                );
            } else {
                draw_scrolling(buf, inner, app, lines, true);
            }
        }
        Tab::Weights => draw_weights(buf, inner, app),
        Tab::Artifacts => {
            let lines = artifact_lines(app);
            if lines.is_empty() {
                hint(
                    buf,
                    inner,
                    &["no artifacts", "", "attach one with run.log_artifact(path)"],
                );
            } else {
                draw_scrolling(buf, inner, app, lines, false);
            }
        }
    }
}

/// Show lines with a vertical offset, keeping the offset within bounds.
fn draw_scrolling(
    buf: &mut Buffer,
    area: Rect,
    app: &mut App,
    lines: Vec<Line<'static>>,
    can_follow: bool,
) {
    let max = lines.len().saturating_sub(area.height as usize);
    if can_follow && app.follow {
        app.scroll = max;
    }
    app.scroll = app.scroll.min(max);
    if can_follow && app.scroll == max {
        app.follow = true;
    }
    Paragraph::new(lines)
        .scroll((app.scroll.min(u16::MAX as usize) as u16, 0))
        .render(area, buf);
    if max > 0 {
        let position = format!(
            " {}-{} of {} ",
            app.scroll + 1,
            app.scroll + area.height as usize,
            max + area.height as usize
        );
        let width = position.len() as u16;
        if width < area.width {
            buf.set_string(area.right() - width, area.y, position, DIM);
        }
    }
}

// ---------------------------------------------------------------------------
// Charts
// ---------------------------------------------------------------------------

fn draw_charts(buf: &mut Buffer, area: Rect, app: &mut App) {
    let names = app.metric_names();
    let system = app.tab == Tab::System;
    let [info, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(area);

    if names.is_empty() {
        if !app.metric_filter.is_empty() {
            hint(
                buf,
                body,
                &[
                    &format!("nothing matches /{}", app.metric_filter),
                    "",
                    "esc clears the filter",
                ],
            );
        } else if system {
            hint(
                buf,
                body,
                &[
                    "no system samples yet",
                    "",
                    "CPU, memory and GPU load are sampled every 10 seconds",
                ],
            );
        } else {
            hint(
                buf,
                body,
                &[
                    "nothing logged yet",
                    "",
                    "log metrics with run.log({\"loss\": value})",
                ],
            );
        }
        return;
    }
    app.panel = app.panel.min(names.len() - 1);

    // Fewer metrics than the grid has room for get larger charts.
    let cols = ((body.width / 46).clamp(1, 4) as usize).min(names.len());
    let rows = ((body.height / 10).clamp(1, 5) as usize).min(names.len().div_ceil(cols));
    app.grid = Grid { cols, rows };
    let per_page = app.grid.per_page();
    let first = if app.zoom {
        app.panel
    } else {
        app.panel / per_page * per_page
    };
    let last = if app.zoom {
        first + 1
    } else {
        (first + per_page).min(names.len())
    };

    let sep = app.look.glyphs().sep;
    let mut notes: Vec<Span> = vec![Span::raw(" ")];
    let mut note = |text: String, style: Style| {
        if notes.len() > 1 {
            notes.push(Span::styled(sep, DIM));
        }
        notes.push(Span::styled(text, style));
    };
    let on = Style::new().fg(Color::Yellow);
    if app.smoothing() > 0.0 {
        note(format!("smooth {}", app.smoothing()), on);
    }
    if app.log_y {
        note("log scale".into(), on);
    }
    if system || app.x_time {
        note("against time".into(), if system { DIM } else { on });
    }
    if !app.metric_filter.is_empty() || app.input == Some(Input::Metrics) {
        note(format!("/{}", app.metric_filter), on);
    }
    note(
        if app.zoom {
            format!("{} of {}", first + 1, names.len())
        } else if names.len() > per_page {
            format!("{}-{} of {}", first + 1, last, names.len())
        } else {
            format!(
                "{} metric{}",
                names.len(),
                if names.len() == 1 { "" } else { "s" }
            )
        },
        DIM,
    );
    buf.set_line(info.x, info.y, &Line::from(notes), info.width);

    let app = &*app;
    let focused = app.focus == Focus::Main;
    if app.zoom {
        draw_panel(buf, body, app, &names[first], focused, true);
        return;
    }
    let row_areas = Layout::vertical(vec![Constraint::Ratio(1, rows as u32); rows]).split(body);
    for (i, name) in names[first..last].iter().enumerate() {
        let col_areas = Layout::horizontal(vec![Constraint::Ratio(1, cols as u32); cols])
            .spacing(2)
            .split(row_areas[i / cols]);
        let selected = focused && first + i == app.panel;
        draw_panel(buf, col_areas[i % cols], app, name, selected, false);
    }
}

fn draw_panel(buf: &mut Buffer, area: Rect, app: &App, name: &str, selected: bool, zoomed: bool) {
    if area.height < 3 || area.width < 12 {
        return;
    }
    let system = app.tab == Tab::System;
    let axis = if system || app.x_time {
        XAxis::Time
    } else {
        XAxis::Step
    };
    let weight = app.smoothing();
    let glyphs = app.look.glyphs();

    let mut lines: Vec<chart::Line> = Vec::new();
    let mut legend: Vec<Line<'static>> = Vec::new();
    let mut title = vec![Span::styled(
        format!(
            " {} ",
            glyphs.truncate(name, (area.width as usize).saturating_sub(12).max(8))
        ),
        if selected {
            Style::new()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            BOLD
        },
    )];
    for (color_index, run) in app.shown() {
        let Some(data) = app.data(&run.meta.id) else {
            continue;
        };
        let scalars = if system { &data.system } else { &data.scalars };
        let Some(series) = scalars.get(name) else {
            continue;
        };
        let color = chart::color(color_index);
        let raw = series::points(series, axis, run.meta.created);
        if weight > 0.0 {
            let mut smoothed = raw.clone();
            series::smooth(&mut smoothed, weight);
            lines.push(chart::Line::new(color, raw).faint());
            lines.push(chart::Line::new(color, smoothed));
        } else {
            lines.push(chart::Line::new(color, raw));
        }
        let Some(last) = series.last() else { continue };
        let value_style = if last.is_finite() {
            Style::new().fg(color)
        } else {
            Style::new().fg(Color::Red)
        };
        title.push(Span::styled(format!(" {}", fmt::num(last)), value_style));
        if zoomed {
            let finite = series.values.iter().copied().filter(|v| v.is_finite());
            let (min, max) = finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
            let swatch = glyphs.swatch.to_string().repeat(3);
            let mut spans = vec![
                Span::styled(format!(" {swatch} "), Style::new().fg(color)),
                Span::raw(format!("{}  ", glyphs.truncate(&run.meta.name, 28))),
                Span::styled(format!("last {}", fmt::num(last)), value_style),
            ];
            if min <= max {
                spans.push(Span::raw(format!(
                    "  min {}  max {}",
                    fmt::num(min),
                    fmt::num(max)
                )));
            }
            spans.push(Span::styled(
                format!("  {} points", fmt::count(series.len() as u64)),
                DIM,
            ));
            let bad = series.values.iter().filter(|v| !v.is_finite()).count();
            if bad > 0 {
                spans.push(Span::styled(
                    format!("  {bad} nan/inf"),
                    Style::new().fg(Color::Red),
                ));
            }
            legend.push(Line::from(spans));
        }
    }
    buf.set_line(area.x, area.y, &Line::from(title), area.width);

    let legend_rows = (legend.len() as u16).min(area.height / 3);
    let chart_area = Rect::new(
        area.x,
        area.y + 1,
        area.width,
        area.height - 1 - legend_rows,
    );
    Chart {
        lines: &lines,
        x_axis: axis,
        log_y: app.log_y,
        look: app.look,
        grid: true,
    }
    .render(chart_area, buf);
    for (i, line) in legend.iter().take(legend_rows as usize).enumerate() {
        buf.set_line(area.x, chart_area.bottom() + i as u16, line, area.width);
    }
}

// ---------------------------------------------------------------------------
// Text tabs
// ---------------------------------------------------------------------------

/// Colour the small graphic that ends a table row: everything after the
/// last run of two spaces.
fn tint_last_column(line: Line<'static>, color: Color) -> Line<'static> {
    let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
    match text.trim_end().rfind("  ") {
        Some(at) => {
            let (before, graphic) = text.split_at(at + 2);
            Line::from(vec![
                Span::raw(before.to_owned()),
                Span::styled(graphic.to_owned(), Style::new().fg(color)),
            ])
        }
        None => line,
    }
}

/// Lines of an aligned table: the header dim, the rest plain.
fn table_lines(table: &Table, indent: &str) -> Vec<Line<'static>> {
    table
        .render(&PLAIN_TEXT)
        .lines()
        .enumerate()
        .map(|(i, text)| {
            let text = format!("{indent}{text}");
            if i == 0 {
                Line::styled(text, DIM)
            } else {
                Line::raw(text)
            }
        })
        .collect()
}

fn pair_lines(rows: Vec<(String, Vec<Span<'static>>)>) -> Vec<Line<'static>> {
    let key_width = rows.iter().map(|(k, _)| style::width(k)).max().unwrap_or(0);
    rows.into_iter()
        .map(|(key, value)| {
            let pad = " ".repeat(key_width - style::width(&key) + 2);
            let mut spans = vec![Span::styled(format!("  {key}{pad}"), DIM)];
            spans.extend(value);
            Line::from(spans)
        })
        .collect()
}

fn text(value: impl Into<String>) -> Vec<Span<'static>> {
    vec![Span::raw(value.into())]
}

fn overview_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let Some(run) = app.current() else {
        return Vec::new();
    };
    let glyphs = app.look.glyphs();
    let meta = &run.meta;
    let status = run.status_at(app.now);
    let (mark, mark_style) = status_mark(status, glyphs);
    let mut lines = vec![Line::from(vec![
        Span::styled(format!(" {mark} "), mark_style),
        Span::styled(meta.name.clone(), BOLD),
        Span::styled(format!("  {}  ", meta.id), DIM),
        Span::styled(status.to_string(), mark_style),
    ])];

    let mut rows: Vec<(String, Vec<Span<'static>>)> = vec![
        ("project".into(), text(&meta.project)),
        (
            "started".into(),
            text(format!(
                "{} ({})",
                fmt::datetime(meta.created),
                fmt::ago(app.now, meta.created)
            )),
        ),
        (
            "runtime".into(),
            text(fmt::duration(run.runtime_at(app.now))),
        ),
        (
            "step".into(),
            text(match run.last_step() {
                Some(step) => format!(
                    "{} ({} log calls)",
                    fmt::count(step),
                    fmt::count(run.summary.records)
                ),
                None => "nothing logged yet".into(),
            }),
        ),
    ];
    if let (Some(share), Some(total)) = (run.progress(), meta.total_steps) {
        const BAR: usize = 24;
        let done = ((share * BAR as f64).floor() as usize).min(BAR);
        rows.push((
            "progress".into(),
            vec![
                Span::styled(
                    glyphs.bar_done.to_string().repeat(done),
                    Style::new().fg(Color::Green),
                ),
                Span::styled(glyphs.bar_left.to_string().repeat(BAR - done), DIM),
                Span::raw(format!(
                    " {} of {} steps",
                    fmt::percent(share),
                    fmt::count(total)
                )),
            ],
        ));
    }
    if let Some(rate) = run.rate_at(app.now) {
        rows.push(("speed".into(), text(fmt::rate(rate))));
    }
    if let Some(left) = run.eta_at(app.now) {
        rows.push((
            "left".into(),
            vec![
                Span::styled(fmt::duration(left), Style::new().fg(Color::Green)),
                Span::raw(format!(" (done around {})", fmt::clock(app.now + left))),
            ],
        ));
    }
    if let (Status::Running, Some(request)) = (status, run.stop_request()) {
        let mut said = format!("asked to stop {}", fmt::ago(app.now, request.t));
        if !request.reason.is_empty() {
            said.push_str(&format!(": {}", request.reason));
        }
        rows.push((
            "stop".into(),
            vec![Span::styled(said, Style::new().fg(Color::Yellow))],
        ));
    }
    if !meta.host.is_empty() {
        rows.push((
            "host".into(),
            text(format!("{} (pid {})", meta.host, meta.pid)),
        ));
    }
    if !meta.command.is_empty() {
        rows.push((
            "command".into(),
            text(glyphs.truncate(&meta.command.join(" "), width.saturating_sub(14).max(20))),
        ));
    }
    if let Some(git) = &meta.git {
        let mut value = text(format!(
            "{}{}",
            &git.commit[..git.commit.len().min(10)],
            if git.branch.is_empty() {
                String::new()
            } else {
                format!(" on {}", git.branch)
            }
        ));
        if git.dirty {
            value.push(Span::styled(
                " (uncommitted changes)",
                Style::new().fg(Color::Yellow),
            ));
        }
        rows.push(("git".into(), value));
    }
    if !meta.tags.is_empty() {
        rows.push((
            "tags".into(),
            vec![Span::styled(
                meta.tags.join(", "),
                Style::new().fg(Color::Cyan),
            )],
        ));
    }
    if !meta.notes.is_empty() {
        rows.push(("notes".into(), text(meta.notes.replace('\n', " "))));
    }
    if let Some(error) = &meta.error {
        rows.push((
            "error".into(),
            vec![Span::styled(
                error.replace('\n', " "),
                Style::new().fg(Color::Red),
            )],
        ));
    }
    lines.extend(pair_lines(rows));

    let mut section = |title: &str, entries: Vec<(String, serde_json::Value)>| {
        if entries.is_empty() {
            return;
        }
        lines.push(Line::raw(""));
        lines.push(Line::styled(format!(" {title}"), BOLD));
        lines.extend(pair_lines(
            entries
                .into_iter()
                .map(|(k, v)| (k, text(fmt::value(&v))))
                .collect(),
        ));
    };
    section("config", flatten(&meta.config));
    section("summary", flatten(&meta.summary));
    section("environment", flatten(&meta.env));

    let scalars = app.data(&meta.id).map(|d| &d.scalars);
    if !run.summary.metrics.is_empty() {
        lines.push(Line::raw(""));
        lines.push(Line::styled(" metrics", BOLD));
        let mut table = Table::new()
            .column("NAME", Align::Left)
            .column("LAST", Align::Right)
            .column("MIN", Align::Right)
            .column("MAX", Align::Right)
            .column("MEAN", Align::Right)
            .column("COUNT", Align::Right)
            .column("TREND", Align::Left);
        // Whether each row ends in a trend, which is drawn in colour.
        let mut drawn: Vec<bool> = Vec::new();
        for (name, m) in &run.summary.metrics {
            let number = |v: Option<f64>| v.map(fmt::num).unwrap_or_else(|| "-".into());
            let trend = scalars
                .and_then(|s| s.get(name))
                .map(|s| sparkline(&s.values, 20, glyphs))
                .unwrap_or_default();
            drawn.push(!trend.trim().is_empty());
            table.row(vec![
                Cell::new(glyphs.truncate(name, 36)),
                Cell::new(fmt::num(m.last.0)),
                Cell::new(number(m.min())),
                Cell::new(number(m.max())),
                Cell::new(number(m.mean())),
                Cell::new(fmt::count(m.total())),
                Cell::new(trend),
            ]);
        }
        let mut rows = table_lines(&table, "  ").into_iter();
        lines.extend(rows.next());
        lines.extend(rows.zip(drawn).map(|(row, drawn)| {
            if drawn {
                tint_last_column(row, Color::Cyan)
            } else {
                row
            }
        }));
    }
    lines
}

fn event_lines(app: &App) -> Vec<Line<'static>> {
    let Some(data) = app.current().and_then(|run| app.data(&run.meta.id)) else {
        return Vec::new();
    };
    data.events
        .iter()
        .map(|event| {
            let level_style = match event.level {
                ounce::Level::Debug => DIM,
                ounce::Level::Info => Style::new().fg(Color::Blue),
                ounce::Level::Warn => Style::new().fg(Color::Yellow),
                ounce::Level::Error => Style::new().fg(Color::Red),
            };
            let mut spans = vec![
                Span::styled(format!(" {}  ", fmt::clock(event.t)), DIM),
                Span::styled(format!("{:<5}", event.level.as_str()), level_style),
                Span::raw(format!("  {}", event.msg.replace('\n', " "))),
            ];
            let mut extra: Vec<String> = Vec::new();
            let fields = event.data.as_object();
            if let (Some(step), false) = (event.s, fields.is_some_and(|f| f.contains_key("step"))) {
                extra.push(format!("step={step}"));
            }
            if let Some(fields) = fields {
                extra.extend(fields.iter().map(|(k, v)| format!("{k}={}", fmt::value(v))));
            } else if !event.data.is_null() {
                extra.push(fmt::value(&event.data));
            }
            if !extra.is_empty() {
                spans.push(Span::styled(format!("  {}", extra.join(" ")), DIM));
            }
            Line::from(spans)
        })
        .collect()
}

/// What the program printed, a line each, with the time it was printed.
fn output_lines(app: &App) -> Vec<Line<'static>> {
    let Some(data) = app.current().and_then(|run| app.data(&run.meta.id)) else {
        return Vec::new();
    };
    data.output
        .iter()
        .map(|record| {
            // The program's colour codes mean nothing in here.
            let text = fmt::strip_escapes(&record.text).replace('\t', "    ");
            Line::from(vec![
                Span::styled(format!(" {}  ", fmt::clock(record.t)), DIM),
                if record.err {
                    Span::styled(text, Style::new().fg(Color::Yellow))
                } else {
                    Span::raw(text)
                },
            ])
        })
        .collect()
}

fn artifact_lines(app: &App) -> Vec<Line<'static>> {
    let Some(data) = app.current().and_then(|run| app.data(&run.meta.id)) else {
        return Vec::new();
    };
    if data.artifacts.is_empty() {
        return Vec::new();
    }
    let mut table = Table::new()
        .column("NAME", Align::Left)
        .column("VERSION", Align::Left)
        .column("KIND", Align::Left)
        .column("SIZE", Align::Right)
        .column("FILES", Align::Right)
        .column("STEP", Align::Right)
        .column("LOGGED", Align::Left)
        .column("ALIASES", Align::Left)
        .column("", Align::Left);
    for record in &data.artifacts {
        table.row(vec![
            Cell::new(&record.name),
            Cell::new(format!("v{}", record.version)),
            Cell::new(&record.kind),
            Cell::new(fmt::bytes(record.size)),
            Cell::new(fmt::count(record.files.len() as u64)),
            Cell::new(record.s.map(fmt::count).unwrap_or_else(|| "-".into())),
            Cell::new(fmt::ago(app.now, record.t)),
            Cell::new(record.aliases.join(",")),
            Cell::new(if record.stored { "" } else { "reference only" }),
        ]);
    }
    table_lines(&table, " ")
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

fn draw_weights(buf: &mut Buffer, area: Rect, app: &mut App) {
    let count = app.tensor_rows().len();
    if count == 0 {
        if app.metric_filter.is_empty() {
            hint(
                buf,
                area,
                &[
                    "no weight statistics",
                    "",
                    "record them with run.log_weights(model)",
                    "or run.watch(model)",
                ],
            );
        } else {
            hint(
                buf,
                area,
                &[
                    &format!("nothing matches /{}", app.metric_filter),
                    "",
                    "esc clears the filter",
                ],
            );
        }
        return;
    }
    app.tensor = app.tensor.min(count - 1);
    let app = &*app;
    let glyphs = app.look.glyphs();
    let rows = app.tensor_rows();

    let mut table = Table::new()
        .column("NAME", Align::Left)
        .column("KIND", Align::Left)
        .column("SHAPE", Align::Right)
        .column("MEAN", Align::Right)
        .column("STD", Align::Right)
        .column("NORM", Align::Right)
        .column("ZEROS", Align::Right)
        .column("DISTRIBUTION", Align::Left)
        .column("", Align::Left);
    for record in &rows {
        let stats = &record.stats;
        let number = |v: f64| {
            if v.is_finite() {
                fmt::num(v)
            } else {
                "-".into()
            }
        };
        let zeros = if stats.n > 0 {
            100.0 * stats.zeros as f64 / stats.n as f64
        } else {
            0.0
        };
        let mut problems = Vec::new();
        if stats.nan > 0 {
            problems.push(format!("{} nan", fmt::count(stats.nan)));
        }
        if stats.inf > 0 {
            problems.push(format!("{} inf", fmt::count(stats.inf)));
        }
        table.row(vec![
            Cell::new(glyphs.truncate(&record.name, 32)),
            Cell::new(&record.kind),
            Cell::new(fmt::shape(&record.shape, glyphs.times)),
            Cell::new(number(stats.mean.0)),
            Cell::new(number(stats.std.0)),
            Cell::new(number(stats.norm.0)),
            Cell::new(format!("{zeros:.0}%")),
            Cell::new(bars(
                &stats.hist.rebin(stats.hist.lo.0, stats.hist.hi.0, 20),
                glyphs,
            )),
            Cell::new(problems.join(", ")),
        ]);
    }
    let lines = table_lines(&table, " ");

    // The list takes what it needs up to half the pane; the rest shows how
    // the selected tensor's distribution moved over time.
    let list_height = (lines.len() as u16).min((area.height / 2).max(3));
    let [list, _, detail] = Layout::vertical([
        Constraint::Length(list_height),
        Constraint::Length(1),
        Constraint::Min(0),
    ])
    .areas(area);
    let body = list_height.saturating_sub(1) as usize;
    let offset = app.tensor.saturating_sub(body.saturating_sub(1));
    buf.set_line(list.x, list.y, &lines[0], list.width);
    let focused = app.focus == Focus::Main;
    for (row, (index, line)) in lines
        .iter()
        .skip(1)
        .enumerate()
        .skip(offset)
        .take(body)
        .enumerate()
    {
        let y = list.y + 1 + row as u16;
        buf.set_line(list.x, y, line, list.width);
        let record = rows[index];
        if record.stats.nan > 0 || record.stats.inf > 0 {
            buf.set_style(
                Rect::new(list.x, y, list.width, 1),
                Style::new().fg(Color::Red),
            );
        }
        if index == app.tensor {
            let highlight = if focused {
                Style::new().bg(Color::DarkGray).fg(Color::White)
            } else {
                BOLD
            };
            buf.set_style(Rect::new(list.x, y, list.width, 1), highlight);
        }
    }

    let selected = rows[app.tensor];
    let history = app.tensor_history(&selected.name, &selected.kind);
    if detail.height < 4 || history.is_empty() {
        return;
    }
    let finite = |v: f64| v.is_finite().then_some(v);
    let lo = history
        .iter()
        .filter_map(|t| finite(t.stats.hist.lo.0))
        .fold(f64::INFINITY, f64::min);
    let hi = history
        .iter()
        .filter_map(|t| finite(t.stats.hist.hi.0))
        .fold(f64::NEG_INFINITY, f64::max);
    let (first, last) = (history[0].s, history[history.len() - 1].s);
    let title = Line::from(vec![
        Span::styled(format!(" {} ", selected.name), BOLD),
        Span::styled(
            format!(
                "{}{}distribution over {} snapshot{}",
                selected.kind,
                glyphs.sep,
                history.len(),
                if history.len() == 1 { "" } else { "s" }
            ),
            DIM,
        ),
    ]);
    buf.set_line(detail.x, detail.y, &title, detail.width);
    if hi.partial_cmp(&lo) != Some(std::cmp::Ordering::Greater) {
        hint(
            buf,
            Rect::new(detail.x, detail.y + 1, detail.width, detail.height - 1),
            &["every value is the same"],
        );
        return;
    }
    let (top_label, bottom_label) = (fmt::num(hi), fmt::num(lo));
    let gutter = (top_label.len().max(bottom_label.len()) + 2) as u16;
    if detail.width <= gutter + 4 {
        return;
    }
    let map = Rect::new(
        detail.x + gutter,
        detail.y + 1,
        detail.width - gutter - 1,
        detail.height - 2,
    );
    let columns: Vec<Vec<f64>> = history
        .iter()
        .map(|t| t.stats.hist.rebin(lo, hi, map.height as usize))
        .collect();
    let color = if selected.kind == "grad" {
        Color::Magenta
    } else {
        Color::Cyan
    };
    heatmap(&columns, map, color, glyphs, buf);
    let label_x = |label: &str| map.x - 1 - label.len() as u16;
    buf.set_string(label_x(&top_label), map.y, &top_label, DIM);
    buf.set_string(label_x(&bottom_label), map.bottom() - 1, &bottom_label, DIM);
    if lo < 0.0 && hi > 0.0 && map.height >= 5 {
        // Mark where zero is: for weights and gradients that is the centre
        // of interest.
        let row = ((hi / (hi - lo)) * (map.height as f64 - 1.0)).round() as u16;
        if row > 0 && row < map.height - 1 {
            buf.set_string(label_x("0"), map.y + row, "0", DIM);
        }
    }
    let left = format!("step {}", fmt::count(first));
    let right = fmt::count(last);
    buf.set_string(map.x, map.bottom(), &left, DIM);
    if map.width as usize > left.len() + right.len() + 2 {
        buf.set_string(map.right() - right.len() as u16, map.bottom(), &right, DIM);
    }
}

// ---------------------------------------------------------------------------
// Footer and help
// ---------------------------------------------------------------------------

fn draw_footer(buf: &mut Buffer, area: Rect, app: &App) {
    let glyphs = app.look.glyphs();
    if let Some(input) = app.input {
        let (label, value) = match input {
            Input::Runs => ("filter runs", &app.run_filter),
            Input::Metrics => ("filter metrics", &app.metric_filter),
        };
        let line = Line::from(vec![
            Span::styled(format!(" {label}: "), Style::new().fg(Color::Yellow)),
            Span::raw(value.clone()),
            Span::styled(glyphs.caret, Style::new().fg(Color::Yellow)),
            Span::styled(format!("   enter keeps it{}esc clears it", glyphs.sep), DIM),
        ]);
        buf.set_line(area.x, area.y, &line, area.width);
        return;
    }
    let keys: &[(&str, &str)] = match (app.focus, app.tab) {
        (Focus::Runs, _) => &[
            (glyphs.key_up_down, "run"),
            ("space", "pin to compare"),
            (glyphs.key_right, "open"),
            ("/", "filter"),
            ("tab", "view"),
            ("?", "help"),
            ("q", "quit"),
        ],
        (Focus::Main, Tab::Charts | Tab::System) => &[
            (glyphs.key_all_ways, "chart"),
            ("enter", "zoom"),
            ("s", "smooth"),
            ("y", "log"),
            ("x", "time"),
            ("d", "style"),
            ("/", "filter"),
            ("?", "help"),
            ("q", "quit"),
        ],
        (Focus::Main, Tab::Weights) => &[
            (glyphs.key_up_down, "tensor"),
            ("/", "filter"),
            (glyphs.key_left, "runs"),
            ("tab", "view"),
            ("?", "help"),
            ("q", "quit"),
        ],
        (Focus::Main, _) => &[
            (glyphs.key_up_down, "scroll"),
            (glyphs.key_left, "runs"),
            ("tab", "view"),
            ("?", "help"),
            ("q", "quit"),
        ],
    };
    let mut spans = vec![Span::raw(" ")];
    for (key, action) in keys {
        spans.push(Span::styled(*key, Style::new().fg(Color::Cyan)));
        spans.push(Span::styled(format!(" {action}   "), DIM));
    }
    buf.set_line(area.x, area.y, &Line::from(spans), area.width);
    let (text, live_style) = if app.anything_running() {
        (
            format!("{} live ", glyphs.running),
            Style::new().fg(Color::Green),
        )
    } else {
        (format!("{} idle ", glyphs.idle), DIM)
    };
    if area.width > 60 {
        buf.set_string(area.right() - 7, area.y, text, live_style);
    }
}

fn draw_help(buf: &mut Buffer, area: Rect, app: &App) {
    let glyphs = app.look.glyphs();
    let arrows = |keys: &str, letters: &str| {
        if glyphs.key_up_down.is_ascii() {
            // The ASCII style names the letter keys; the arrows work too.
            format!("{letters}  arrows")
        } else {
            format!("{keys}  {letters}")
        }
    };
    let marks = [
        glyphs.running,
        glyphs.finished,
        glyphs.failed,
        glyphs.crashed,
        glyphs.interrupted,
        glyphs.stopped,
    ]
    .join(" ");
    let keys: Vec<(String, String)> = [
        (arrows("↑ ↓", "j k"), "move in the focused pane"),
        (arrows("← →", "h l"), "switch between runs and the view"),
        ("space".into(), "pin a run: pinned runs share the charts"),
        ("c".into(), "unpin every run"),
        ("tab  1-7".into(), "change view"),
        ("enter  z".into(), "zoom the selected chart, and back"),
        ("[ ]  pgup pgdn".into(), "previous and next page"),
        ("g G  home end".into(), "first and last"),
        ("s".into(), "smoothing: off, 0.6, 0.9, 0.97, 0.99"),
        ("y".into(), "logarithmic vertical axis"),
        ("x".into(), "plot against time instead of step"),
        ("d".into(), "drawing style: blocks, line, braille, ascii"),
        ("/".into(), "filter what the focused pane lists"),
        ("esc".into(), "step back: zoom, filter, pane"),
        ("?".into(), "this help"),
        ("q  ctrl-c".into(), "quit"),
        (String::new(), ""),
        (marks, "running finished failed crashed interrupted stopped"),
        (glyphs.pin.into(), "the run's colour on the charts"),
        (String::new(), "any key closes this"),
    ]
    .into_iter()
    .map(|(key, action)| (key, action.to_owned()))
    .collect();
    let width = 66.min(area.width.saturating_sub(4));
    let height = (keys.len() as u16 + 2).min(area.height.saturating_sub(2));
    let popup = Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    );
    Clear.render(popup, buf);
    let block = Block::bordered()
        .border_set(glyphs.border)
        .title(" Keys ")
        .border_style(Style::new().fg(Color::Cyan));
    let inner = block.inner(popup);
    block.render(popup, buf);
    let lines: Vec<Line> = keys
        .iter()
        .map(|(key, action)| {
            Line::from(vec![
                Span::styled(format!(" {key:<16}"), Style::new().fg(Color::Cyan)),
                Span::styled(
                    action.as_str(),
                    if key.is_empty() { DIM } else { Style::new() },
                ),
            ])
        })
        .collect();
    Paragraph::new(lines).render(inner, buf);
}

/// Used by tests to render one frame without a terminal.
#[cfg(test)]
pub(crate) fn render_to_text(app: &mut App, width: u16, height: u16) -> String {
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("test terminal");
    terminal.draw(|frame| draw(frame, app)).expect("draw");
    chart::buffer_to_text(terminal.backend().buffer(), false)
}
