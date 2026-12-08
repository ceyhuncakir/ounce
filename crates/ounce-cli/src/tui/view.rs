//! Drawing the dashboard. Reads the [`App`]; the only things written back
//! are layout facts that key handling needs (page sizes, clamped offsets).

use ounce::{Status, flatten};
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Widget};

use super::app::{App, Focus, Grid, Input, Panel, Tab};
use super::custom::{Builder, Custom, Field, Kind, Of, Picker};
use crate::chart::{self, Chart, XAxis, bars, heatmap, sparkline};
use crate::commands::aggregate;
use crate::commands::plot::{SettingAxis, XKind, setting};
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

pub(crate) fn draw(frame: &mut Frame<'_>, app: &mut App) {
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
    if app.builder.is_some() {
        draw_builder(buf, area, app);
    }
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
            let problem = app.sync_problem.as_ref().and_then(|p| {
                p.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone()
            });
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
            .map_or_else(|| "-".into(), |s| fmt::compact(s as f64));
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
                        run.last_step().map_or_else(
                            || "no steps".into(),
                            |s| format!("step {}", fmt::count(s))
                        ),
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
    let panels = app.panels();
    let system = app.tab == Tab::System;
    let [info, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(0)]).areas(area);

    if panels.is_empty() {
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
    app.panel = app.panel.min(panels.len() - 1);

    // Fewer charts than the grid has room for get larger ones.
    let cols = ((body.width / 46).clamp(1, 4) as usize).min(panels.len());
    let rows = ((body.height / 10).clamp(1, 5) as usize).min(panels.len().div_ceil(cols));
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
        (first + per_page).min(panels.len())
    };

    let sep = app.look.glyphs().sep;
    let mut notes: Vec<Span<'_>> = vec![Span::raw(" ")];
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
    match (&app.x, system) {
        (_, true) => note("against time".into(), DIM),
        (XKind::Time, _) => note("against time".into(), on),
        (XKind::Metric(other), _) => note(format!("against {other}"), on),
        (XKind::Config(key), _) => note(format!("each run's last value against {key}"), on),
        (XKind::Step, _) => {}
    }
    if let Some((from, to)) = app.window {
        // Along whatever the chart that was zoomed into is drawn against.
        let x = app.selected_x();
        note(
            format!(
                "from {} to {}",
                place(&x, from, false),
                place(&x, to, false)
            ),
            on,
        );
    }
    if !app.metric_filter.is_empty() || app.input == Some(Input::Metrics) {
        note(format!("/{}", app.metric_filter), on);
    }
    let mine = panels
        .iter()
        .filter(|panel| matches!(panel, Panel::Mine(_)))
        .count();
    let metrics = panels.len() - mine;
    note(
        if app.zoom {
            format!("{} of {}", first + 1, panels.len())
        } else if panels.len() > per_page {
            format!("{}-{} of {}", first + 1, last, panels.len())
        } else {
            let counted = format!("{metrics} metric{}", if metrics == 1 { "" } else { "s" });
            if mine > 0 {
                format!("{mine} of your own, {counted}")
            } else {
                counted
            }
        },
        DIM,
    );
    buf.set_line(info.x, info.y, &Line::from(notes), info.width);

    let focused = app.focus == Focus::Main;
    if app.zoom {
        // The cursor and the zoom keys need to know how far the chart's
        // data reaches and how many columns it is drawn on.
        app.span = draw_one(buf, body, app, &panels[first], focused, true);
        app.plot_cols = body.width.saturating_sub(8).max(2);
        return;
    }
    let app = &*app;
    let row_areas = Layout::vertical(vec![Constraint::Ratio(1, rows as u32); rows]).split(body);
    for (i, panel) in panels[first..last].iter().enumerate() {
        let col_areas = Layout::horizontal(vec![Constraint::Ratio(1, cols as u32); cols])
            .spacing(2)
            .split(row_areas[i / cols]);
        let selected = focused && first + i == app.panel;
        draw_one(buf, col_areas[i % cols], app, panel, selected, false);
    }
}

/// What one chart of curves or points shows, however it came to be on the
/// screen: drawn for a metric, or put together by the user.
struct Spec {
    title: String,
    /// The metrics on it; each run on the charts has a curve for each.
    metrics: Vec<String>,
    x: XKind,
    log_y: bool,
    /// Of the system load, not of what the run logged.
    system: bool,
    /// One of the user's own, which can be about metrics that no run on
    /// the charts has.
    mine: bool,
}

/// Draw the chart at one place of the grid. Returns how far its data
/// reaches along the horizontal axis, where there is an "along".
fn draw_one(
    buf: &mut Buffer,
    area: Rect,
    app: &App,
    panel: &Panel,
    selected: bool,
    zoomed: bool,
) -> Option<(f64, f64)> {
    match panel {
        Panel::Metric(name) => {
            let system = app.tab == Tab::System;
            let spec = Spec {
                title: name.clone(),
                metrics: vec![name.clone()],
                x: if system { XKind::Time } else { app.x.clone() },
                log_y: app.log_y,
                system,
                mine: false,
            };
            draw_spec(buf, area, app, &spec, selected, zoomed)
        }
        Panel::Mine(at) => {
            let chart = app.board.charts.get(*at)?;
            draw_mine(buf, area, app, chart, selected, zoomed)
        }
    }
}

/// Draw a chart of the user's.
fn draw_mine(
    buf: &mut Buffer,
    area: Rect,
    app: &App,
    chart: &Custom,
    selected: bool,
    zoomed: bool,
) -> Option<(f64, f64)> {
    match chart.kind {
        Kind::Bars => draw_bars(buf, area, app, chart, selected),
        Kind::Boxes => draw_boxes(buf, area, app, chart, selected),
        Kind::Violins => draw_violins(buf, area, app, chart, selected),
        Kind::Heatmap => draw_heatmap(buf, area, app, chart, selected),
        Kind::Histogram => draw_distribution(buf, area, app, chart, selected, false),
        Kind::Density => draw_distribution(buf, area, app, chart, selected, true),
        Kind::Bands => return draw_bands(buf, area, app, chart, selected, zoomed),
        Kind::Cumulative => return draw_cumulative(buf, area, app, chart, selected, zoomed),
        Kind::Lines | Kind::Points => {}
    }
    if !matches!(chart.kind, Kind::Lines | Kind::Points) {
        return None;
    }
    let spec = Spec {
        title: chart.name(),
        metrics: chart.metrics.clone(),
        x: chart.x(),
        log_y: chart.log,
        system: false,
        mine: true,
    };
    draw_spec(buf, area, app, &spec, selected, zoomed)
}

/// What a chart is drawn against, as the word written at its horizontal
/// axis.
fn axis_word(x: &XKind) -> String {
    match x {
        XKind::Step => "step".to_owned(),
        XKind::Time => "time".to_owned(),
        XKind::Metric(name) | XKind::Config(name) => name.clone(),
    }
}

/// A place on the horizontal axis, in words: `step 1,200`, `2m 03s`,
/// `epoch 3`. With `named`, it says what it is a place on.
fn place(x: &XKind, at: f64, named: bool) -> String {
    match x {
        XKind::Step => {
            let step = fmt::count(at.round().max(0.0) as u64);
            if named { format!("step {step}") } else { step }
        }
        XKind::Time => fmt::duration(at.max(0.0)),
        XKind::Metric(name) | XKind::Config(name) => {
            if named {
                format!("{name} {}", fmt::num(at))
            } else {
                fmt::num(at)
            }
        }
    }
}

fn panel_title(name: &str, width: u16, selected: bool, glyphs: &Glyphs) -> Span<'static> {
    Span::styled(
        format!(
            " {} ",
            glyphs.truncate(name, (width as usize).saturating_sub(12).max(8))
        ),
        if selected {
            Style::new()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            BOLD
        },
    )
}

/// Draw one chart of curves. Returns how far its data reaches along the
/// horizontal axis, whatever stretch of that is being shown.
fn draw_spec(
    buf: &mut Buffer,
    area: Rect,
    app: &App,
    spec: &Spec,
    selected: bool,
    zoomed: bool,
) -> Option<(f64, f64)> {
    if area.height < 3 || area.width < 12 {
        return None;
    }
    if let XKind::Config(key) = &spec.x {
        return draw_setting_panel(buf, area, app, spec, key, selected, zoomed);
    }
    let x = &spec.x;
    let axis = match x {
        XKind::Time => XAxis::Time,
        XKind::Metric(_) => XAxis::Value,
        _ => XAxis::Step,
    };
    let weight = app.smoothing();
    let glyphs = app.look.glyphs();
    let runs = app.shown();
    // Several metrics on one chart have to be told apart as well as the
    // runs. With one run on the charts, each metric gets a colour. With
    // several, every run keeps the colour it has everywhere else, and the
    // metrics are told apart by a mark on the curve.
    let several = spec.metrics.len() > 1;
    let by_metric = several && runs.len() == 1;

    /// One curve on this chart: one metric of one run.
    struct Shown {
        color: Color,
        mark: Option<char>,
        run: String,
        metric: usize,
        raw: Vec<(f64, f64)>,
        smooth: Vec<(f64, f64)>,
        last: f64,
        /// Values that are not numbers.
        bad: usize,
    }
    let mut shown: Vec<Shown> = Vec::new();
    for (color_index, run) in &runs {
        let Some(data) = app.data(&run.meta.id) else {
            continue;
        };
        let scalars = if spec.system {
            &data.system
        } else {
            &data.scalars
        };
        for (metric, name) in spec.metrics.iter().enumerate() {
            let Some(series) = scalars.get(name) else {
                continue;
            };
            // Smoothing follows the order things were logged in, so it
            // comes before the points are moved along another axis.
            let raw = series::points(series, axis, run.meta.created);
            let mut smooth = raw.clone();
            if weight > 0.0 {
                series::smooth(&mut smooth, weight);
            }
            let (raw, smooth) = match x {
                XKind::Metric(other) => match scalars.get(other) {
                    Some(other) => (
                        series::against(&raw, other),
                        series::against(&smooth, other),
                    ),
                    None => continue,
                },
                _ => (raw, smooth),
            };
            shown.push(Shown {
                color: chart::color(if by_metric { metric } else { *color_index }),
                mark: (several && !by_metric)
                    .then(|| glyphs.markers[metric % glyphs.markers.len()]),
                run: run.meta.name.clone(),
                metric,
                raw,
                smooth,
                last: series.last().unwrap_or(f64::NAN),
                bad: series.values.iter().filter(|v| !v.is_finite()).count(),
            });
        }
    }
    let mut title = vec![panel_title(&spec.title, area.width, selected, glyphs)];
    if shown.is_empty() && spec.mine {
        // A chart of the user's is there whatever the runs on it have.
        buf.set_line(area.x, area.y, &Line::from(title), area.width);
        let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
        let what = spec.metrics.join(", ");
        let lacking = match x {
            XKind::Metric(other) => format!("no run on the charts has {what} and {other}"),
            _ => format!("no run on the charts has logged {what}"),
        };
        hint(buf, below, &[&lacking]);
        return None;
    }
    // Joined into a line only where that makes a curve.
    let joined = shown.iter().all(|s| series::is_ordered(&s.raw));
    let extent = shown
        .iter()
        .flat_map(|s| s.raw.iter().map(|p| p.0))
        .filter(|x| x.is_finite())
        .fold(None, |extent: Option<(f64, f64)>, x| match extent {
            Some((lo, hi)) => Some((lo.min(x), hi.max(x))),
            None => Some((x, x)),
        });
    let cut = |points: &[(f64, f64)]| -> Vec<(f64, f64)> {
        match app.window {
            Some((from, to)) if joined => series::window(points, from, to),
            Some((from, to)) => points
                .iter()
                .copied()
                .filter(|p| (from..=to).contains(&p.0))
                .collect(),
            None => points.to_vec(),
        }
    };

    if several && !by_metric {
        // Which mark is which metric: the colours say which run.
        for (metric, name) in spec.metrics.iter().enumerate() {
            title.push(Span::styled(
                format!(
                    " {} {}",
                    glyphs.markers[metric % glyphs.markers.len()],
                    glyphs.truncate(name, 18)
                ),
                DIM,
            ));
        }
    }
    let mut lines: Vec<chart::Line> = Vec::new();
    let mut legend: Vec<Line<'static>> = Vec::new();
    let cursor = app.pointer.filter(|_| zoomed && joined);
    for one in &shown {
        let (raw, smooth) = (cut(&one.raw), cut(&one.smooth));
        if joined {
            if weight > 0.0 {
                lines.push(chart::Line::new(one.color, raw.clone()).faint());
            }
            lines.push(chart::Line::new(one.color, smooth.clone()).marked(one.mark));
        } else {
            lines.push(
                chart::Line::new(one.color, smooth.clone())
                    .scattered()
                    .marked(one.mark),
            );
        }
        let value_style = if one.last.is_finite() {
            Style::new().fg(one.color)
        } else {
            Style::new().fg(Color::Red)
        };
        let metric = &spec.metrics[one.metric];
        if by_metric {
            // Each metric by its name, in its colour, with its last value.
            title.push(Span::styled(
                format!(" {} {}", glyphs.truncate(metric, 18), fmt::num(one.last)),
                value_style,
            ));
        } else if !several {
            title.push(Span::styled(
                format!(" {}", fmt::num(one.last)),
                value_style,
            ));
        }
        if !zoomed {
            continue;
        }
        let swatch = match one.mark {
            Some(mark) => format!("{0}{mark}{0}", glyphs.swatch),
            None => glyphs.swatch.to_string().repeat(3),
        };
        let label = if several {
            format!(
                "{}  {}",
                glyphs.truncate(&one.run, 20),
                glyphs.truncate(metric, 20)
            )
        } else {
            glyphs.truncate(&one.run, 28)
        };
        let mut spans = vec![
            Span::styled(format!(" {swatch} "), Style::new().fg(one.color)),
            Span::raw(format!("{label}  ")),
        ];
        match cursor.and_then(|at| series::nearest(&smooth, at)) {
            // Under the cursor: the value there, and exactly where "there"
            // is for this run.
            Some((at, value)) => {
                spans.push(Span::styled(
                    fmt::num(value),
                    Style::new().fg(one.color).add_modifier(Modifier::BOLD),
                ));
                spans.push(Span::styled(format!("  at {}", place(x, at, true)), DIM));
            }
            None => {
                spans.push(Span::styled(
                    format!("last {}", fmt::num(one.last)),
                    value_style,
                ));
                let finite = raw.iter().map(|p| p.1).filter(|v| v.is_finite());
                let (min, max) = finite.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(v), hi.max(v))
                });
                if min <= max {
                    spans.push(Span::raw(format!(
                        "  min {}  max {}",
                        fmt::num(min),
                        fmt::num(max)
                    )));
                }
                spans.push(Span::styled(
                    format!("  {} points", fmt::count(raw.len() as u64)),
                    DIM,
                ));
            }
        }
        if one.bad > 0 {
            spans.push(Span::styled(
                format!("  {} nan/inf", one.bad),
                Style::new().fg(Color::Red),
            ));
        }
        legend.push(Line::from(spans));
    }
    buf.set_line(area.x, area.y, &Line::from(title), area.width);

    let legend_rows = (legend.len() as u16).min(area.height / 3);
    let chart_area = Rect::new(
        area.x,
        area.y + 1,
        area.width,
        area.height - 1 - legend_rows,
    );
    // What the axes are of. Down the side only where the chart has the
    // screen to itself: in the grid, its name is right above it.
    let across = axis_word(x);
    let down = if zoomed && !several {
        spec.metrics[0].as_str()
    } else {
        ""
    };
    Chart {
        x_axis: axis,
        log_y: spec.log_y,
        grid: true,
        x_range: app.window,
        cursor,
        x_label: &across,
        x_label_apart: zoomed,
        y_label: down,
        ..Chart::new(&lines, app.look)
    }
    .render(chart_area, buf);
    for (i, line) in legend.iter().take(legend_rows as usize).enumerate() {
        buf.set_line(area.x, chart_area.bottom() + i as u16, line, area.width);
    }
    extent
}

/// A chart of bars: one for each listed run, as long as a value of one
/// metric is large. The smallest comes first, as `ounce ls --sort` has
/// them, and the runs on the other charts keep their colours.
fn draw_bars(buf: &mut Buffer, area: Rect, app: &App, chart: &Custom, selected: bool) {
    if area.height < 3 || area.width < 12 {
        return;
    }
    let glyphs = app.look.glyphs();
    let Some(metric) = chart.metrics.first() else {
        return;
    };
    let mut rows: Vec<(&ounce::RunInfo, f64)> = app
        .runs()
        .filter_map(|run| {
            let digest = run.summary.metrics.get(metric)?;
            Some((run, aggregate(digest, chart.value.agg())?))
        })
        .collect();
    // What is not a number has no place in an order: last.
    rows.sort_by(|a, b| {
        b.1.is_finite()
            .cmp(&a.1.is_finite())
            .then(a.1.total_cmp(&b.1))
    });
    let finite = || rows.iter().map(|row| row.1).filter(|v| v.is_finite());
    let lo = finite().fold(f64::INFINITY, f64::min);
    let hi = finite().fold(f64::NEG_INFINITY, f64::max);
    // How far along its row a value reaches, from 0 to 1.
    let log = chart.log && lo > 0.0;
    let from_zero = lo >= 0.0;
    let reach = |value: f64| -> f64 {
        if !value.is_finite() {
            0.0
        } else if log {
            // From the power of ten below the smallest, so that the
            // smallest has a bar too.
            let floor = 10f64.powf(lo.log10().floor());
            let floor = if floor < lo { floor } else { floor / 10.0 };
            (value.ln() - floor.ln()) / (hi.ln() - floor.ln())
        } else if from_zero {
            if hi > 0.0 { value / hi } else { 0.0 }
        } else if hi > lo {
            (value - lo) / (hi - lo)
        } else {
            1.0
        }
    };

    let mut title = vec![panel_title(&chart.name(), area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(
            " {} of {} run{}{}",
            of_words(chart.value),
            rows.len(),
            if rows.len() == 1 { "" } else { "s" },
            if log {
                ", log scale"
            } else if from_zero {
                ""
            } else {
                ", from the lowest"
            }
        ),
        DIM,
    ));
    buf.set_line(area.x, area.y, &Line::from(title), area.width);
    let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
    if rows.is_empty() {
        hint(buf, below, &[&format!("no run here has logged {metric}")]);
        return;
    }

    // More runs than rows: the last row says how many are not shown.
    let fits = below.height as usize;
    let listed = if rows.len() > fits {
        fits.saturating_sub(1)
    } else {
        rows.len()
    };
    let names = rows[..listed]
        .iter()
        .map(|(run, _)| style::width(&run.meta.name))
        .max()
        .unwrap_or(0)
        .min(18)
        .min(below.width as usize / 3);
    let values: Vec<String> = rows[..listed].iter().map(|row| fmt::num(row.1)).collect();
    let value_width = values.iter().map(String::len).max().unwrap_or(0);
    let bar_width = (below.width as usize).saturating_sub(names + value_width + 4);
    let current = app.current().map(|run| run.meta.id.as_str());
    for (i, ((run, value), text)) in rows[..listed].iter().zip(&values).enumerate() {
        let y = below.y + i as u16;
        let color = app.color_of(&run.meta.id).map(chart::color);
        let name_style = match color {
            Some(color) => Style::new().fg(color),
            None => DIM,
        };
        let name_style = if current == Some(run.meta.id.as_str()) {
            name_style.add_modifier(Modifier::BOLD)
        } else {
            name_style
        };
        buf.set_stringn(
            below.x + 1,
            y,
            glyphs.truncate(&run.meta.name, names),
            names,
            name_style,
        );
        // Anything above nothing gets a cell, so that it can be seen.
        let cells = (reach(*value) * bar_width as f64).round() as usize;
        let cells = if value.is_finite() && reach(*value) > 0.0 {
            cells.clamp(1, bar_width.max(1))
        } else {
            0
        }
        .min(bar_width);
        let bar_x = below.x + 1 + names as u16 + 1;
        buf.set_string(
            bar_x,
            y,
            glyphs.bar_done.to_string().repeat(cells),
            Style::new().fg(color.unwrap_or(Color::Gray)),
        );
        let value_style = if value.is_finite() {
            Style::new()
        } else {
            Style::new().fg(Color::Red)
        };
        let value_x = (below.right() as usize).saturating_sub(value_width + 1) as u16;
        buf.set_stringn(
            value_x,
            y,
            format!("{text:>value_width$}"),
            value_width,
            value_style,
        );
    }
    if listed < rows.len() {
        buf.set_stringn(
            below.x + 1,
            below.y + listed as u16,
            format!("and {} more", rows.len() - listed),
            below.width as usize - 1,
            DIM,
        );
    }
}

/// What a chart of a value of each run says it is of.
fn of_words(of: Of) -> &'static str {
    match of {
        Of::Last => "last value",
        Of::Min => "lowest value",
        Of::Max => "highest value",
        Of::Mean => "mean",
    }
}

/// The value of each listed run that a chart of the user's is about: the
/// last, lowest, highest or mean of what the run logged of the chart's
/// metric. Runs without a number there are left out.
fn values_by_run<'a>(app: &'a App, chart: &Custom) -> Vec<(&'a ounce::RunInfo, f64)> {
    let Some(metric) = chart.metrics.first() else {
        return Vec::new();
    };
    app.runs()
        .filter_map(|run| {
            let digest = run.summary.metrics.get(metric)?;
            let value = aggregate(digest, chart.value.agg())?;
            value.is_finite().then_some((run, value))
        })
        .collect()
}

/// The values a setting takes, each once and in order: numbers by size,
/// anything else by name.
fn ordered(values: impl Iterator<Item = serde_json::Value>) -> Vec<String> {
    let mut all: Vec<serde_json::Value> = Vec::new();
    for value in values {
        if !all
            .iter()
            .any(|seen| fmt::value(seen) == fmt::value(&value))
        {
            all.push(value);
        }
    }
    if all.iter().all(serde_json::Value::is_number) {
        all.sort_by(|a, b| {
            let number = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN);
            number(a).total_cmp(&number(b))
        });
    } else {
        all.sort_by_key(fmt::value);
    }
    all.iter().map(fmt::value).collect()
}

/// Where a value lies between the lowest and the highest of some values.
struct Scale {
    lo: f64,
    hi: f64,
    log: bool,
    /// The lowest and the highest of the values themselves, which is what
    /// is written under a plot: the scale may reach a little past them.
    ends: (f64, f64),
}

impl Scale {
    /// The scale that `values` span. Logarithmic only if that was asked for
    /// and all of them are above zero.
    fn of(values: impl Iterator<Item = f64>, log: bool) -> Option<Self> {
        let (lo, hi) = values
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        (lo <= hi).then_some(Self {
            lo,
            hi,
            log: log && lo > 0.0,
            ends: (lo, hi),
        })
    }

    /// From 0 at the lowest to 1 at the highest. Values that are all the
    /// same sit in the middle.
    fn place(&self, value: f64) -> f64 {
        if self.hi <= self.lo {
            0.5
        } else if self.log {
            (value.ln() - self.lo.ln()) / (self.hi.ln() - self.lo.ln())
        } else {
            (value - self.lo) / (self.hi - self.lo)
        }
    }

    /// The same scale with room at both ends: `by` of its length at each.
    /// Values that are all the same get room around them too.
    fn widened(self, by: f64) -> Self {
        if self.log {
            let room = if self.hi > self.lo {
                (self.hi / self.lo).powf(by)
            } else {
                1.5
            };
            return Self {
                lo: self.lo / room,
                hi: self.hi * room,
                ..self
            };
        }
        let room = if self.hi > self.lo {
            (self.hi - self.lo) * by
        } else if self.lo == 0.0 {
            1.0
        } else {
            self.lo.abs() * 0.5
        };
        Self {
            lo: self.lo - room,
            hi: self.hi + room,
            ..self
        }
    }

    /// The lowest and the highest value, written under a plot that starts
    /// at `x` and is `width` cells wide: the lowest from where it lies, the
    /// highest up to where it lies. Between them, where there is room, what
    /// the scale is of.
    fn draw_ends(&self, buf: &mut Buffer, x: u16, y: u16, width: usize, of: &str) {
        let (first, last) = (fmt::num(self.ends.0), fmt::num(self.ends.1));
        let column =
            |value: f64| (self.place(value) * width.saturating_sub(1) as f64).round() as usize;
        let start = column(self.ends.0).min(width.saturating_sub(first.len()));
        buf.set_stringn(x + start as u16, y, &first, width - start, DIM);
        let end = (column(self.ends.1) + 1).min(width);
        // Not where it would run into the other, or say the same again.
        let mut free = (start + first.len(), width);
        if end > start + first.len() + last.len() {
            buf.set_string(x + (end - last.len()) as u16, y, &last, DIM);
            free.1 = end - last.len();
        }
        let named = style::width(of);
        if named > 0 && free.1 >= free.0 + named + 4 {
            let at = free.0 + (free.1 - free.0 - named) / 2;
            buf.set_string(x + at as u16, y, of, DIM);
        }
    }
}

/// The value a `q`-th of the way through `sorted`, between its neighbours
/// where it falls between two.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let at = q * (sorted.len() - 1) as f64;
    let below = sorted[at.floor() as usize];
    let above = sorted[at.ceil() as usize];
    below + (above - below) * (at - at.floor())
}

/// The values of some runs, sorted, for each value of the setting `by`: or
/// all of them together, when there is none to group them by.
fn grouped(rows: &[(&ounce::RunInfo, f64)], by: &str) -> Vec<(String, Vec<f64>)> {
    let mut groups: Vec<(String, Vec<f64>)> = if by.is_empty() {
        vec![(
            "all runs".to_owned(),
            rows.iter().map(|row| row.1).collect(),
        )]
    } else {
        ordered(rows.iter().filter_map(|(run, _)| setting(run, by)))
            .into_iter()
            .map(|label| {
                let values = rows
                    .iter()
                    .filter(|(run, _)| setting(run, by).is_some_and(|v| fmt::value(&v) == label))
                    .map(|row| row.1)
                    .collect();
                (label, values)
            })
            .collect()
    };
    groups.retain(|(_, values)| !values.is_empty());
    for (_, values) in &mut groups {
        values.sort_by(f64::total_cmp);
    }
    groups
}

/// A chart of boxes: how a value of one metric spreads over the listed
/// runs, for each value of a setting. A line from the lowest to the
/// highest, a box from the first quartile to the third, a mark at the
/// median.
fn draw_boxes(buf: &mut Buffer, area: Rect, app: &App, chart: &Custom, selected: bool) {
    if area.height < 3 || area.width < 12 {
        return;
    }
    let glyphs = app.look.glyphs();
    let Some(metric) = chart.metrics.first() else {
        return;
    };
    let rows = values_by_run(app, chart);
    let groups = grouped(&rows, &chart.by);
    let counted: usize = groups.iter().map(|group| group.1.len()).sum();
    let scale = Scale::of(
        groups.iter().flat_map(|group| group.1.iter().copied()),
        chart.log,
    );

    let mut title = vec![panel_title(&chart.name(), area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(
            " {} of {counted} run{}{}",
            of_words(chart.value),
            if counted == 1 { "" } else { "s" },
            if scale.as_ref().is_some_and(|scale| scale.log) {
                ", log scale"
            } else {
                ""
            }
        ),
        DIM,
    ));
    buf.set_line(area.x, area.y, &Line::from(title), area.width);
    let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
    let Some(scale) = scale else {
        let lacking = if rows.is_empty() {
            format!("no run here has logged {metric}")
        } else {
            format!("no run here has {} in its config", chart.by)
        };
        hint(buf, below, &[&lacking]);
        return;
    };

    // A line is kept for the ends of the scale, and one more to say what
    // does not fit.
    let fits = (below.height as usize).saturating_sub(1);
    let listed = if groups.len() > fits {
        fits.saturating_sub(1)
    } else {
        groups.len()
    };
    // Wide enough for what the rows are called, and for what they are of.
    let labels = groups[..listed]
        .iter()
        .map(|(label, _)| style::width(label))
        .max()
        .unwrap_or(0)
        .max(style::width(&chart.by))
        .min(16)
        .min(below.width as usize / 3);
    let texts: Vec<String> = groups[..listed]
        .iter()
        .map(|(_, values)| format!("{} ({})", fmt::num(quantile(values, 0.5)), values.len()))
        .collect();
    let text_width = texts.iter().map(String::len).max().unwrap_or(0);
    let plot = (below.width as usize).saturating_sub(labels + text_width + 4);
    let plot_x = below.x + 1 + labels as u16 + 1;
    for (i, ((label, values), text)) in groups[..listed].iter().zip(&texts).enumerate() {
        let y = below.y + i as u16;
        let color = chart::color(i);
        let tint = Style::new().fg(color);
        buf.set_stringn(below.x + 1, y, glyphs.truncate(label, labels), labels, tint);
        if plot >= 3 {
            let cell = |value: f64| -> u16 {
                plot_x + (scale.place(value) * (plot - 1) as f64).round() as u16
            };
            let (lowest, highest) = (values[0], values[values.len() - 1]);
            let line = glyphs.axis_h.to_string();
            for x in cell(lowest)..=cell(highest) {
                buf.set_string(x, y, &line, tint);
            }
            if values.len() > 1 {
                let end = glyphs.axis_v.to_string();
                buf.set_string(cell(lowest), y, &end, tint);
                buf.set_string(cell(highest), y, &end, tint);
                let solid = glyphs.bar_done.to_string();
                for x in cell(quantile(values, 0.25))..=cell(quantile(values, 0.75)) {
                    buf.set_string(x, y, &solid, tint);
                }
            }
            // The median, standing out from the box it is in.
            buf.set_string(
                cell(quantile(values, 0.5)),
                y,
                glyphs.axis_v.to_string(),
                BOLD,
            );
        }
        let text_x = (below.right() as usize).saturating_sub(text_width + 1) as u16;
        buf.set_stringn(
            text_x,
            y,
            format!("{text:>text_width$}"),
            text_width,
            Style::new(),
        );
    }
    let mut y = below.y + listed as u16;
    if plot >= 3 && y < below.bottom() {
        // What the rows are of, under their names; what the scale is of,
        // between its ends.
        buf.set_stringn(
            below.x + 1,
            y,
            glyphs.truncate(&chart.by, labels),
            labels,
            DIM,
        );
        scale.draw_ends(buf, plot_x, y, plot, metric);
        y += 1;
    }
    if listed < groups.len() && y < below.bottom() {
        buf.set_stringn(
            below.x + 1,
            y,
            format!("and {} more", groups.len() - listed),
            below.width as usize - 1,
            DIM,
        );
    }
}

/// A heatmap: a value of one metric by two settings. A cell for each pair
/// of their values, holding the mean over the runs that have that pair,
/// with a patch that is denser the larger the number is.
fn draw_heatmap(buf: &mut Buffer, area: Rect, app: &App, chart: &Custom, selected: bool) {
    if area.height < 3 || area.width < 12 {
        return;
    }
    let glyphs = app.look.glyphs();
    let Some(metric) = chart.metrics.first() else {
        return;
    };
    let down = chart.by.as_str();
    let across = match chart.x() {
        XKind::Config(key) => key,
        _ => String::new(),
    };
    // The runs that have a number and both settings.
    let placed: Vec<(String, String, f64)> = values_by_run(app, chart)
        .into_iter()
        .filter_map(|(run, value)| {
            Some((
                fmt::value(&setting(run, &across)?),
                fmt::value(&setting(run, down)?),
                value,
            ))
        })
        .collect();
    let having = |key: &str| -> Vec<String> {
        ordered(
            app.runs()
                .filter(|run| {
                    let both = setting(run, &across).is_some() && setting(run, down).is_some();
                    both && run.summary.metrics.contains_key(metric)
                })
                .filter_map(|run| setting(run, key)),
        )
    };
    let (columns, lines) = (having(&across), having(down));
    let mean = |column: &str, line: &str| -> Option<f64> {
        let (sum, count) = placed
            .iter()
            .filter(|(x, y, _)| x == column && y == line)
            .fold((0.0, 0usize), |(sum, count), cell| {
                (sum + cell.2, count + 1)
            });
        (count > 0).then(|| sum / count as f64)
    };
    let scale = Scale::of(
        columns
            .iter()
            .flat_map(|column| lines.iter().filter_map(|line| mean(column, line))),
        chart.log,
    );

    let mut title = vec![panel_title(&chart.name(), area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(
            " {}, mean of the runs in a cell, {} run{}{}",
            of_words(chart.value),
            placed.len(),
            if placed.len() == 1 { "" } else { "s" },
            if scale.as_ref().is_some_and(|scale| scale.log) {
                ", log scale"
            } else {
                ""
            }
        ),
        DIM,
    ));
    buf.set_line(area.x, area.y, &Line::from(title), area.width);
    let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
    let Some(scale) = scale else {
        hint(
            buf,
            below,
            &[&format!("no run here has {metric}, {across} and {down}")],
        );
        return;
    };

    let texts = |column: &str| -> Vec<String> {
        lines
            .iter()
            .map(|line| mean(column, line).map_or_else(|| "-".to_owned(), fmt::num))
            .collect()
    };
    let number = columns
        .iter()
        .flat_map(|column| texts(column))
        .map(|text| text.len())
        .max()
        .unwrap_or(1);
    // A patch of two cells, a gap, the number; and a gap to the next.
    let cell = columns
        .iter()
        .map(|column| style::width(column))
        .max()
        .unwrap_or(0)
        .max(number + 3)
        + 2;
    let labels = lines
        .iter()
        .map(|line| style::width(line))
        .max()
        .unwrap_or(0)
        .max(style::width(down))
        .min(14)
        .min(below.width as usize / 3);
    let room = (below.width as usize).saturating_sub(labels + 2);
    let across_fit = (room / cell).clamp(1, columns.len().max(1));
    let down_fit = (below.height as usize).saturating_sub(1);
    let listed = if lines.len() > down_fit {
        down_fit.saturating_sub(1)
    } else {
        lines.len()
    };
    let first_x = below.x + 1 + labels as u16 + 1;

    // The heading: what the lines are of, then what each column is.
    buf.set_stringn(
        below.x + 1,
        below.y,
        glyphs.truncate(down, labels),
        labels,
        DIM,
    );
    for (i, column) in columns.iter().take(across_fit).enumerate() {
        let text = glyphs.truncate(column, cell - 2);
        let x = first_x + (i * cell) as u16;
        buf.set_stringn(x, below.y, format!("{text:>0$}", cell - 2), cell - 2, BOLD);
    }
    // After the last of them: how many more there are, and what the
    // columns are of.
    let more = if across_fit < columns.len() {
        format!("+{} ", columns.len() - across_fit)
    } else {
        String::new()
    };
    let x = first_x + (across_fit * cell) as u16;
    if x < below.right() {
        buf.set_stringn(
            x,
            below.y,
            format!("{more}{across}"),
            (below.right() - x) as usize,
            DIM,
        );
    }
    let shades = glyphs.shades;
    for (j, line) in lines.iter().take(listed).enumerate() {
        let y = below.y + 1 + j as u16;
        buf.set_stringn(below.x + 1, y, glyphs.truncate(line, labels), labels, BOLD);
        for (i, column) in columns.iter().take(across_fit).enumerate() {
            let x = first_x + (i * cell) as u16;
            match mean(column, line) {
                Some(value) => {
                    let level = (scale.place(value) * (shades.len() - 1) as f64).round() as usize;
                    let patch = shades[level.min(shades.len() - 1)].to_string().repeat(2);
                    let text = fmt::num(value);
                    let at = x + (cell - 2 - text.len().min(cell - 2)) as u16;
                    if cell - 2 >= text.len() + 3 {
                        buf.set_string(at - 3, y, patch, Style::new().fg(Color::Cyan));
                    }
                    buf.set_stringn(at, y, text, cell - 2, Style::new());
                }
                // No run has this pair.
                None => buf.set_string(x + (cell - 3) as u16, y, "-", DIM),
            }
        }
    }
    if listed < lines.len() {
        buf.set_stringn(
            below.x + 1,
            below.y + 1 + listed as u16,
            format!("and {} more", lines.len() - listed),
            below.width as usize - 1,
            DIM,
        );
    }
}

/// How thickly `values` lie along `scale`, at each of `columns` places from
/// its lowest to its highest: the smooth curve through what a histogram
/// shows in steps, 1 where they lie thickest.
///
/// Counted on a grid a few times finer than the columns and then smoothed,
/// so that it costs the same for a dozen values as for a million.
fn thickness(values: &[f64], scale: &Scale, columns: usize) -> Vec<f64> {
    const FINER: usize = 4;
    let bins = (columns * FINER).max(1);
    let mut counts = vec![0.0f64; bins];
    let (mut n, mut sum, mut squares) = (0.0f64, 0.0f64, 0.0f64);
    for value in values {
        let at = scale.place(*value);
        if !at.is_finite() {
            continue;
        }
        counts[((at * bins as f64) as usize).min(bins - 1)] += 1.0;
        n += 1.0;
        sum += at;
        squares += at * at;
    }
    if n == 0.0 {
        return vec![0.0; columns];
    }
    // How far to smooth: the usual rule of thumb, from how much the values
    // vary and how many there are. All of it in parts of the scale.
    let deviation = (squares / n - (sum / n).powi(2)).max(0.0).sqrt();
    let quartile = |q: f64| -> f64 {
        let mut seen = 0.0;
        for (bin, count) in counts.iter().enumerate() {
            seen += count;
            if seen >= q * n {
                return (bin as f64 + 0.5) / bins as f64;
            }
        }
        1.0
    };
    let middle = quartile(0.75) - quartile(0.25);
    let varies = if middle > 0.0 {
        deviation.min(middle / 1.34)
    } else {
        deviation
    };
    // Never so little that a single value would be thinner than a column.
    let width = (0.9 * varies * n.powf(-0.2)).max(1.0 / columns.max(1) as f64);
    let sigma = width * bins as f64;
    let reach = ((3.0 * sigma).ceil() as usize).clamp(1, bins);
    let weights: Vec<f64> = (0..=reach)
        .map(|d| (-((d * d) as f64) / (2.0 * sigma * sigma)).exp())
        .collect();
    let smooth: Vec<f64> = (0..bins)
        .map(|bin| {
            let from = bin.saturating_sub(reach);
            let to = (bin + reach).min(bins - 1);
            (from..=to)
                .map(|other| counts[other] * weights[bin.abs_diff(other)])
                .sum()
        })
        .collect();
    let mut heights: Vec<f64> = smooth
        .chunks(FINER)
        .map(|column| column.iter().sum::<f64>() / column.len() as f64)
        .collect();
    heights.resize(columns, 0.0);
    let most = heights.iter().copied().fold(0.0, f64::max);
    if most > 0.0 {
        for height in &mut heights {
            *height /= most;
        }
    }
    heights
}

/// A filled shape, finer than the cells it is drawn in: at each column as
/// high as `heights` says, from 0 to 1 of the room there is. It grows up
/// from the bottom of its `rows` rows, or, `mirrored`, both ways from their
/// middle.
///
/// A cell can be filled from the bottom to any eighth of its height. Below
/// the middle of a mirrored shape it has to be filled from the top instead,
/// and that is the cell which is empty to the same eighth, with its two
/// colours exchanged. The ASCII style has no part cells: it fills whole
/// ones, and marks the edge of the shape with a lighter character.
#[expect(
    clippy::too_many_arguments,
    reason = "where, how large, of what, which way and in what colour: each is one thing"
)]
fn fill_shape(
    buf: &mut Buffer,
    x: u16,
    top: u16,
    rows: u16,
    heights: &[f64],
    mirrored: bool,
    color: Color,
    glyphs: &Glyphs,
) {
    let levels = glyphs.bars;
    let tint = Style::new().fg(color);
    // Nothing is drawn past the edge of the screen, however the shape was
    // asked for.
    let screen = buf.area;
    let within = |column: usize, y: u16| -> Option<(u16, u16)> {
        let at = x.checked_add(u16::try_from(column).ok()?)?;
        (at < screen.right() && y < screen.bottom()).then_some((at, y))
    };
    if !mirrored || rows < 2 {
        let steps = rows as usize * levels.len();
        let base = top + rows.saturating_sub(1);
        for (column, height) in heights.iter().enumerate() {
            if *height <= 0.0 || !height.is_finite() {
                continue;
            }
            // Whatever is there at all shows a step.
            let mut left = ((height * steps as f64).round() as usize).clamp(1, steps.max(1));
            for row in 0..rows {
                if left == 0 {
                    break;
                }
                let here = left.min(levels.len());
                if let Some((at, y)) = within(column, base - row) {
                    buf.set_string(at, y, levels[here - 1].to_string(), tint);
                }
                left -= here;
            }
        }
        return;
    }
    let half = rows / 2;
    // The first row below the middle.
    let centre = top + half;
    if levels.iter().all(char::is_ascii) {
        for (column, height) in heights.iter().enumerate() {
            if *height <= 0.0 || !height.is_finite() {
                continue;
            }
            let reach = height * f64::from(half);
            for out in 0..half {
                let cover = (reach - f64::from(out)).clamp(0.0, 1.0);
                // The rows nearest the middle show whatever is there.
                let mark = if cover >= 0.75 {
                    "#"
                } else if cover >= 0.25 || out == 0 {
                    ":"
                } else {
                    break;
                };
                for y in [centre - 1 - out, centre + out] {
                    if let Some((at, y)) = within(column, y) {
                        buf.set_string(at, y, mark, tint);
                    }
                }
            }
        }
        return;
    }
    let steps = half as usize * levels.len();
    for (column, height) in heights.iter().enumerate() {
        if *height <= 0.0 || !height.is_finite() {
            continue;
        }
        let total = ((height * steps as f64).round() as usize).clamp(1, steps);
        for out in 0..half {
            let here = total
                .saturating_sub(out as usize * levels.len())
                .min(levels.len());
            if here == 0 {
                break;
            }
            if let Some((at, y)) = within(column, centre - 1 - out) {
                buf.set_string(at, y, levels[here - 1].to_string(), tint);
            }
            if let Some((at, y)) = within(column, centre + out) {
                if here == levels.len() {
                    buf.set_string(at, y, levels[here - 1].to_string(), tint);
                } else {
                    buf.set_string(
                        at,
                        y,
                        levels[levels.len() - here - 1].to_string(),
                        tint.add_modifier(Modifier::REVERSED),
                    );
                }
            }
        }
    }
}

/// A chart of violins: how a value of one metric spreads over the listed
/// runs, for each value of a setting, as a shape. It is thick where the
/// runs lie close together and thin where they are few, which a box does
/// not show; a mark stands at the median.
fn draw_violins(buf: &mut Buffer, area: Rect, app: &App, chart: &Custom, selected: bool) {
    if area.height < 3 || area.width < 12 {
        return;
    }
    let glyphs = app.look.glyphs();
    let Some(metric) = chart.metrics.first() else {
        return;
    };
    let rows = values_by_run(app, chart);
    let groups = grouped(&rows, &chart.by);
    let counted: usize = groups.iter().map(|group| group.1.len()).sum();
    // With room at both ends: a shape tails off past its last value.
    let scale = Scale::of(
        groups.iter().flat_map(|group| group.1.iter().copied()),
        chart.log,
    )
    .map(|scale| scale.widened(0.06));

    let mut title = vec![panel_title(&chart.name(), area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(
            " {} of {counted} run{}{}",
            of_words(chart.value),
            if counted == 1 { "" } else { "s" },
            if scale.as_ref().is_some_and(|scale| scale.log) {
                ", log scale"
            } else {
                ""
            }
        ),
        DIM,
    ));
    buf.set_line(area.x, area.y, &Line::from(title), area.width);
    let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
    let Some(scale) = scale else {
        let lacking = if rows.is_empty() {
            format!("no run here has logged {metric}")
        } else {
            format!("no run here has {} in its config", chart.by)
        };
        hint(buf, below, &[&lacking]);
        return;
    };

    // Every shape gets the same even number of rows, half of them above
    // its middle; the last line is for the ends of the scale.
    let room = (below.height as usize).saturating_sub(1);
    let fits = (room / 2).max(1);
    let listed = if groups.len() > fits {
        fits.saturating_sub(1).max(1).min(groups.len())
    } else {
        groups.len()
    };
    let tall = ((room / listed) & !1).clamp(2, 8);
    // Wide enough for what the rows are called, and for what they are of.
    let labels = groups[..listed]
        .iter()
        .map(|(label, _)| style::width(label))
        .max()
        .unwrap_or(0)
        .max(style::width(&chart.by))
        .min(16)
        .min(below.width as usize / 3);
    let texts: Vec<String> = groups[..listed]
        .iter()
        .map(|(_, values)| format!("{} ({})", fmt::num(quantile(values, 0.5)), values.len()))
        .collect();
    let text_width = texts.iter().map(String::len).max().unwrap_or(0);
    let plot = (below.width as usize).saturating_sub(labels + text_width + 4);
    let plot_x = below.x + 1 + labels as u16 + 1;
    let mut drawn = 0u16;
    for (i, ((label, values), text)) in groups[..listed].iter().zip(&texts).enumerate() {
        let top = below.y + (i * tall) as u16;
        if top + tall as u16 > below.bottom() {
            break;
        }
        drawn = (i + 1) as u16 * tall as u16;
        // The row just above the middle carries what is written.
        let middle = top + (tall / 2) as u16 - 1;
        let color = chart::color(i);
        buf.set_stringn(
            below.x + 1,
            middle,
            glyphs.truncate(label, labels),
            labels,
            Style::new().fg(color),
        );
        if plot >= 3 {
            let heights = thickness(values, &scale, plot);
            fill_shape(buf, plot_x, top, tall as u16, &heights, true, color, glyphs);
            let median =
                plot_x + (scale.place(quantile(values, 0.5)) * (plot - 1) as f64).round() as u16;
            for y in [middle, middle + 1] {
                buf.set_string(median, y, glyphs.axis_v.to_string(), BOLD);
            }
        }
        let text_x = (below.right() as usize).saturating_sub(text_width + 1) as u16;
        buf.set_stringn(
            text_x,
            middle,
            format!("{text:>text_width$}"),
            text_width,
            Style::new(),
        );
    }
    let mut y = below.y + drawn;
    if plot >= 3 && y < below.bottom() {
        buf.set_stringn(
            below.x + 1,
            y,
            glyphs.truncate(&chart.by, labels),
            labels,
            DIM,
        );
        scale.draw_ends(buf, plot_x, y, plot, metric);
        y += 1;
    }
    if listed < groups.len() && y < below.bottom() {
        buf.set_stringn(
            below.x + 1,
            y,
            format!("and {} more", groups.len() - listed),
            below.width as usize - 1,
            DIM,
        );
    }
}

/// How often a metric took each of its values, for each run on the charts:
/// as the bars of a histogram, or, `smooth`, as the curve through them. The
/// runs are one above the other and share the scale under them, so their
/// shapes can be compared.
fn draw_distribution(
    buf: &mut Buffer,
    area: Rect,
    app: &App,
    chart: &Custom,
    selected: bool,
    smooth: bool,
) {
    if area.height < 3 || area.width < 12 {
        return;
    }
    let glyphs = app.look.glyphs();
    let Some(metric) = chart.metrics.first() else {
        return;
    };
    let runs: Vec<(Color, &str, Vec<f64>)> = app
        .shown()
        .into_iter()
        .filter_map(|(color, run)| {
            let series = app.data(&run.meta.id)?.scalars.get(metric)?;
            let values: Vec<f64> = series
                .values
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            (!values.is_empty()).then(|| (chart::color(color), run.meta.name.as_str(), values))
        })
        .collect();
    let total: usize = runs.iter().map(|run| run.2.len()).sum();
    let scale = Scale::of(runs.iter().flat_map(|run| run.2.iter().copied()), chart.log);
    // A curve tails off past the last value; bars end with it.
    let scale = if smooth {
        scale.map(|scale| scale.widened(0.06))
    } else {
        scale
    };

    let mut title = vec![panel_title(&chart.name(), area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(
            " {} value{}{}",
            fmt::count(total as u64),
            if total == 1 { "" } else { "s" },
            if scale.as_ref().is_some_and(|scale| scale.log) {
                ", log scale"
            } else {
                ""
            }
        ),
        DIM,
    ));
    buf.set_line(area.x, area.y, &Line::from(title), area.width);
    let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
    let Some(scale) = scale else {
        hint(
            buf,
            below,
            &[&format!("no run on the charts has logged {metric}")],
        );
        return;
    };

    // Every run gets a strip of the same height, as tall as there is room
    // for; the line under them is for the ends of the scale.
    let rows = (below.height as usize).saturating_sub(1).max(1);
    let listed = runs.len().min(rows);
    let tall = (rows / listed).max(1);
    let labels = runs[..listed]
        .iter()
        .map(|run| style::width(run.1))
        .max()
        .unwrap_or(0)
        .min(14)
        .min(below.width as usize / 4);
    let bins = (below.width as usize)
        .saturating_sub(labels + 3)
        .clamp(1, 120);
    let plot_x = below.x + 1 + labels as u16 + 1;
    for (i, (color, name, values)) in runs[..listed].iter().enumerate() {
        let top = below.y + (i * tall) as u16;
        let base = top + tall as u16 - 1;
        if base >= below.bottom() {
            break;
        }
        buf.set_stringn(
            below.x + 1,
            base,
            glyphs.truncate(name, labels),
            labels,
            Style::new().fg(*color),
        );
        let heights = if smooth {
            thickness(values, &scale, bins)
        } else {
            let mut counts = vec![0.0f64; bins];
            for value in values {
                let bin = (scale.place(*value) * bins as f64) as usize;
                counts[bin.min(bins - 1)] += 1.0;
            }
            let most = counts.iter().copied().fold(1.0, f64::max);
            counts.iter().map(|count| count / most).collect()
        };
        fill_shape(
            buf,
            plot_x,
            top,
            tall as u16,
            &heights,
            false,
            *color,
            glyphs,
        );
    }
    let under = below.y + (listed * tall) as u16;
    if under < below.bottom() {
        scale.draw_ends(buf, plot_x, under, bins, metric);
    }
}

/// A cumulative chart: for every value along the bottom, the share of the
/// listed runs whose own value is at or below it. A curve that rises early
/// is of runs that ended low. One curve for each value of a setting, when
/// the chart groups them by one.
fn draw_cumulative(
    buf: &mut Buffer,
    area: Rect,
    app: &App,
    chart: &Custom,
    selected: bool,
    zoomed: bool,
) -> Option<(f64, f64)> {
    if area.height < 3 || area.width < 12 {
        return None;
    }
    let glyphs = app.look.glyphs();
    let metric = chart.metrics.first()?;
    let rows = values_by_run(app, chart);
    let groups = grouped(&rows, &chart.by);
    let counted: usize = groups.iter().map(|group| group.1.len()).sum();
    let scale = Scale::of(
        groups.iter().flat_map(|group| group.1.iter().copied()),
        chart.log,
    );

    let mut title = vec![panel_title(&chart.name(), area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(
            " {} of {counted} run{}",
            of_words(chart.value),
            if counted == 1 { "" } else { "s" }
        ),
        DIM,
    ));
    buf.set_line(area.x, area.y, &Line::from(title), area.width);
    let Some(scale) = scale else {
        let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
        let lacking = if rows.is_empty() {
            format!("no run here has logged {metric}")
        } else {
            format!("no run here has {} in its config", chart.by)
        };
        hint(buf, below, &[&lacking]);
        return None;
    };

    let x = chart.x();
    let cursor = app.pointer.filter(|_| zoomed);
    let mut lines: Vec<chart::Line> = Vec::new();
    let mut legend: Vec<Line<'static>> = Vec::new();
    for (i, (label, values)) in groups.iter().enumerate() {
        let color = chart::color(i);
        let n = values.len() as f64;
        // A step up at each run's value: from the share below it to the
        // share at or below it.
        let mut steps: Vec<(f64, f64)> = Vec::with_capacity(values.len() * 2 + 2);
        steps.push((scale.lo, 0.0));
        for (seen, value) in values.iter().enumerate() {
            steps.push((*value, seen as f64 / n));
            steps.push((*value, (seen + 1) as f64 / n));
        }
        steps.push((scale.hi, 1.0));
        let steps = match app.window {
            Some((from, to)) => series::window(&steps, from, to),
            None => steps,
        };
        lines.push(chart::Line::new(color, steps));
        if zoomed {
            let mut spans = vec![
                Span::styled(
                    format!(" {} ", glyphs.swatch.to_string().repeat(3)),
                    Style::new().fg(color),
                ),
                Span::raw(format!(
                    "{}  {} run{}  ",
                    glyphs.truncate(label, 28),
                    values.len(),
                    if values.len() == 1 { "" } else { "s" }
                )),
            ];
            match cursor {
                Some(at) => {
                    let below = values.iter().filter(|value| **value <= at).count();
                    spans.push(Span::styled(
                        format!("{} of {}", below, values.len()),
                        Style::new().fg(color).add_modifier(Modifier::BOLD),
                    ));
                    spans.push(Span::styled(
                        format!("  at or below {}", place(&x, at, true)),
                        DIM,
                    ));
                }
                None => spans.push(Span::raw(format!(
                    "half at or below {}",
                    fmt::num(quantile(values, 0.5))
                ))),
            }
            legend.push(Line::from(spans));
        }
    }

    let legend_rows = (legend.len() as u16).min(area.height / 3);
    let chart_area = Rect::new(
        area.x,
        area.y + 1,
        area.width,
        area.height - 1 - legend_rows,
    );
    Chart {
        x_axis: XAxis::Value,
        log_x: scale.log,
        grid: true,
        x_range: app.window,
        cursor,
        x_label: metric,
        x_label_apart: zoomed,
        y_label: if zoomed { "share of runs" } else { "" },
        ..Chart::new(&lines, app.look)
    }
    .render(chart_area, buf);
    for (i, line) in legend.iter().take(legend_rows as usize).enumerate() {
        buf.set_line(area.x, chart_area.bottom() + i as u16, line, area.width);
    }
    Some((scale.lo, scale.hi))
}

/// A chart of bands: the runs on the charts taken together, as the mean of
/// their curves with the range they span behind it. One band for each value
/// of a setting, when the chart groups them by one.
fn draw_bands(
    buf: &mut Buffer,
    area: Rect,
    app: &App,
    chart: &Custom,
    selected: bool,
    zoomed: bool,
) -> Option<(f64, f64)> {
    if area.height < 3 || area.width < 12 {
        return None;
    }
    let glyphs = app.look.glyphs();
    let metric = chart.metrics.first()?;
    let x = chart.x();
    let axis = if x == XKind::Time {
        XAxis::Time
    } else {
        XAxis::Step
    };
    let weight = app.smoothing();
    /// The curves of the runs that are taken together.
    type Curves = Vec<Vec<(f64, f64)>>;
    // The runs on the charts, by what they are grouped by.
    let mut groups: Vec<(String, Curves)> = Vec::new();
    for (_, run) in app.shown() {
        let Some(series) = app
            .data(&run.meta.id)
            .and_then(|data| data.scalars.get(metric))
        else {
            continue;
        };
        let label = if chart.by.is_empty() {
            "all runs".to_owned()
        } else {
            match setting(run, &chart.by) {
                Some(value) => format!("{}={}", chart.by, fmt::value(&value)),
                None => format!("no {}", chart.by),
            }
        };
        let mut points = series::points(series, axis, run.meta.created);
        if weight > 0.0 {
            series::smooth(&mut points, weight);
        }
        match groups.iter_mut().find(|(known, _)| *known == label) {
            Some((_, curves)) => curves.push(points),
            None => groups.push((label, vec![points])),
        }
    }
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    let runs: usize = groups.iter().map(|group| group.1.len()).sum();

    let mut title = vec![panel_title(&chart.name(), area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(" {runs} run{}", if runs == 1 { "" } else { "s" }),
        DIM,
    ));
    if groups.is_empty() {
        buf.set_line(area.x, area.y, &Line::from(title), area.width);
        let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
        hint(
            buf,
            below,
            &[&format!("no run on the charts has logged {metric}")],
        );
        return None;
    }

    let inside = |at: f64| {
        app.window
            .is_none_or(|(from, to)| (from..=to).contains(&at))
    };
    let cursor = app.pointer.filter(|_| zoomed);
    let mut lines: Vec<chart::Line> = Vec::new();
    let mut legend: Vec<Line<'static>> = Vec::new();
    let mut extent: Option<(f64, f64)> = None;
    for (i, (label, curves)) in groups.iter().enumerate() {
        let color = chart::color(i);
        let band = crate::groups::band(curves);
        for point in &band {
            extent = Some(match extent {
                Some((lo, hi)) => (lo.min(point.0), hi.max(point.0)),
                None => (point.0, point.0),
            });
        }
        let seen: Vec<_> = band
            .iter()
            .copied()
            .filter(|point| inside(point.0))
            .collect();
        let mean: Vec<(f64, f64)> = seen.iter().map(|&(at, mean, ..)| (at, mean)).collect();
        let last = band.last().copied();
        if let Some((_, mean, ..)) = last {
            title.push(Span::styled(
                format!(" {}", fmt::num(mean)),
                Style::new().fg(color),
            ));
        }
        if zoomed {
            let mut spans = vec![
                Span::styled(
                    format!(" {} ", glyphs.swatch.to_string().repeat(3)),
                    Style::new().fg(color),
                ),
                Span::raw(format!(
                    "{}  {} run{}  ",
                    glyphs.truncate(label, 28),
                    curves.len(),
                    if curves.len() == 1 { "" } else { "s" }
                )),
            ];
            // Under the cursor: the mean there and the range around it.
            let there = cursor.and_then(|at| {
                band.iter()
                    .min_by(|a, b| (a.0 - at).abs().total_cmp(&(b.0 - at).abs()))
            });
            match (there, last) {
                (Some(&(at, mean, low, high)), _) => {
                    spans.push(Span::styled(
                        fmt::num(mean),
                        Style::new().fg(color).add_modifier(Modifier::BOLD),
                    ));
                    spans.push(Span::styled(
                        format!(
                            "  from {} to {}  at {}",
                            fmt::num(low),
                            fmt::num(high),
                            place(&x, at, true)
                        ),
                        DIM,
                    ));
                }
                (None, Some((_, mean, low, high))) => {
                    spans.push(Span::styled(
                        format!("last {}", fmt::num(mean)),
                        Style::new().fg(color),
                    ));
                    spans.push(Span::raw(format!(
                        "  from {} to {}",
                        fmt::num(low),
                        fmt::num(high)
                    )));
                }
                (None, None) => {}
            }
            legend.push(Line::from(spans));
        }
        lines.push(
            chart::Line::new(color, mean).with_band(
                seen.iter()
                    .map(|&(at, _, low, high)| (at, low, high))
                    .collect(),
            ),
        );
    }
    buf.set_line(area.x, area.y, &Line::from(title), area.width);

    let legend_rows = (legend.len() as u16).min(area.height / 3);
    let chart_area = Rect::new(
        area.x,
        area.y + 1,
        area.width,
        area.height - 1 - legend_rows,
    );
    let across = axis_word(&x);
    Chart {
        x_axis: axis,
        log_y: chart.log,
        grid: true,
        x_range: app.window,
        cursor,
        x_label: &across,
        x_label_apart: zoomed,
        y_label: if zoomed { metric } else { "" },
        ..Chart::new(&lines, app.look)
    }
    .render(chart_area, buf);
    for (i, line) in legend.iter().take(legend_rows as usize).enumerate() {
        buf.set_line(area.x, chart_area.bottom() + i as u16, line, area.width);
    }
    extent
}

/// A chart of one point per listed run: the last value of a metric against
/// one of the runs' settings. The runs on the other charts keep their
/// colours; the rest are grey.
fn draw_setting_panel(
    buf: &mut Buffer,
    area: Rect,
    app: &App,
    spec: &Spec,
    key: &str,
    selected: bool,
    zoomed: bool,
) -> Option<(f64, f64)> {
    let glyphs = app.look.glyphs();
    let name = spec.metrics.first()?.as_str();
    let points: Vec<(&ounce::RunInfo, serde_json::Value, f64)> = app
        .runs()
        .filter_map(|run| {
            let value = setting(run, key)?;
            let last = run.summary.metrics.get(name)?.last.0;
            Some((run, value, last))
        })
        .collect();
    let mut title = vec![panel_title(&spec.title, area.width, selected, glyphs)];
    title.push(Span::styled(
        format!(
            " {} run{}",
            points.len(),
            if points.len() == 1 { "" } else { "s" }
        ),
        DIM,
    ));
    buf.set_line(area.x, area.y, &Line::from(title), area.width);
    let below = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
    if points.is_empty() {
        hint(
            buf,
            below,
            &[&format!("no run here has both {key} and {name}")],
        );
        return None;
    }
    let values: Vec<serde_json::Value> = points.iter().map(|(_, v, _)| v.clone()).collect();
    let axis = SettingAxis::new(&values);
    let placed: Vec<(f64, f64, &ounce::RunInfo)> = points
        .iter()
        .map(|(run, value, last)| (axis.place(value), *last, *run))
        .filter(|(x, ..)| x.is_finite())
        .collect();
    // A setting that spans orders of magnitude, as learning rates do, is
    // spread out evenly only on a log axis.
    let (lo, hi) = placed
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p.0), hi.max(p.0))
        });
    let log_x = axis.categories.is_empty() && lo > 0.0 && hi / lo >= 100.0;

    let mut lines: Vec<chart::Line> = Vec::new();
    let others: Vec<(f64, f64)> = placed
        .iter()
        .filter(|(_, _, run)| app.color_of(&run.meta.id).is_none())
        .map(|&(x, y, _)| (x, y))
        .collect();
    if !others.is_empty() {
        lines.push(chart::Line::new(Color::Gray, others).scattered());
    }
    // On top, each in its colour: the runs that are on the other charts.
    for &(x, y, run) in &placed {
        if let Some(index) = app.color_of(&run.meta.id) {
            lines.push(chart::Line::new(chart::color(index), vec![(x, y)]).scattered());
        }
    }

    let mut legend: Vec<Line<'static>> = Vec::new();
    if zoomed {
        let finite = || placed.iter().filter(|p| p.1.is_finite());
        let (low, high) = (
            finite().min_by(|a, b| a.1.total_cmp(&b.1)),
            finite().max_by(|a, b| a.1.total_cmp(&b.1)),
        );
        if let (Some(low), Some(high)) = (low, high) {
            let said = |p: &(f64, f64, &ounce::RunInfo)| {
                format!(
                    "{} ({}, {key} {})",
                    fmt::num(p.1),
                    glyphs.truncate(&p.2.meta.name, 24),
                    setting(p.2, key)
                        .map(|v| fmt::value(&v))
                        .unwrap_or_default()
                )
            };
            legend.push(Line::from(vec![
                Span::styled(" lowest ", DIM),
                Span::raw(said(low)),
                Span::styled("   highest ", DIM),
                Span::raw(said(high)),
            ]));
        }
    }
    let legend_rows = (legend.len() as u16).min(area.height / 3);
    let chart_area = Rect::new(below.x, below.y, below.width, below.height - legend_rows);
    Chart {
        x_axis: XAxis::Value,
        log_y: spec.log_y,
        log_x,
        grid: true,
        x_names: &axis.categories,
        x_label: key,
        x_label_apart: zoomed,
        y_label: if zoomed { name } else { "" },
        ..Chart::new(&lines, app.look)
    }
    .render(chart_area, buf);
    for (i, line) in legend.iter().take(legend_rows as usize).enumerate() {
        buf.set_line(area.x, chart_area.bottom() + i as u16, line, area.width);
    }
    // No cursor and no zoom on a chart of points: there is no "along" it.
    None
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
            let number = |v: Option<f64>| v.map_or_else(|| "-".into(), fmt::num);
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
            Cell::new(record.s.map_or_else(|| "-".into(), fmt::count)),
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
        let row = ((hi / (hi - lo)) * (f64::from(map.height) - 1.0)).round() as u16;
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
// The form for a chart of one's own
// ---------------------------------------------------------------------------

/// The form a chart is put together in, over everything else: its lines on
/// the left, and on the right the chart as it stands, drawn from the runs
/// on the charts.
fn draw_builder(buf: &mut Buffer, area: Rect, app: &App) {
    let Some(builder) = &app.builder else {
        return;
    };
    let glyphs = app.look.glyphs();
    let width = area.width.saturating_sub(4).min(116);
    let height = area.height.saturating_sub(2).min(28);
    if width < 30 || height < 8 {
        return;
    }
    let popup = Rect::new(
        area.x + (area.width - width) / 2,
        area.y + (area.height - height) / 2,
        width,
        height,
    );
    Clear.render(popup, buf);
    let block = Block::bordered()
        .border_set(glyphs.border)
        .title(if builder.editing.is_some() {
            " Change a chart "
        } else {
            " Add a chart "
        })
        .border_style(Style::new().fg(Color::Cyan));
    let inner = block.inner(popup);
    block.render(popup, buf);

    // Beside the form when there is room for both.
    let form_width = if inner.width >= 88 { 48 } else { inner.width };
    let form = Rect::new(inner.x, inner.y, form_width, inner.height);
    draw_form(buf, form, builder, glyphs);
    let room = inner.width - form_width;
    if room < 34 || inner.height < 8 {
        return;
    }
    let preview = Rect::new(form.right() + 2, inner.y, room - 3, inner.height);
    let draft = builder.draft();
    if draft.metrics.is_empty() {
        hint(
            buf,
            preview,
            &["the chart appears here", "as it is put together"],
        );
    } else {
        draw_mine(buf, preview, app, &draft, false, false);
    }
}

/// The lines of the form. Only the list that has the cursor is spread out;
/// the others say what is chosen in them.
fn draw_form(buf: &mut Buffer, area: Rect, builder: &Builder, glyphs: &Glyphs) {
    const LABEL: usize = 10;
    let width = (area.width as usize).saturating_sub(1);
    let room = width.saturating_sub(LABEL + 1);
    let fields = builder.fields();
    // What the spread-out list can have: the rest, less a line each for
    // the other fields, the gap, what is wrong and the keys.
    let list_rows = (area.height as usize)
        .saturating_sub(fields.len() + 5)
        .max(1);
    let label = |field: Field, text: &str| {
        let style = if builder.field == field {
            Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)
        } else {
            DIM
        };
        Span::styled(format!(" {text:<LABEL$}"), style)
    };
    // One of a few: all of them in a row, the one that is set standing out.
    let one_of = |field: Field, names: &[&str], at: usize| -> Vec<Span<'static>> {
        let focused = builder.field == field;
        let mut spans = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let style = match (i == at, focused) {
                (true, true) => Style::new()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
                (true, false) => BOLD,
                (false, _) => DIM,
            };
            // The brackets say which is set where there is no colour.
            let shown = if i == at {
                format!("[{name}]")
            } else {
                format!(" {name} ")
            };
            spans.push(Span::styled(shown, style));
            spans.push(Span::raw(" "));
        }
        spans
    };
    let picker_lines = |field: Field, name: &str, picker: &Picker, none: &str| {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if builder.field != field {
            let chosen = picker.chosen_labels().join(", ");
            lines.push(Line::from(vec![
                label(field, name),
                if chosen.is_empty() {
                    Span::styled(none.to_owned(), DIM)
                } else {
                    Span::raw(glyphs.truncate(&chosen, room))
                },
            ]));
            return lines;
        }
        let visible = picker.visible();
        lines.push(Line::from(vec![
            label(field, name),
            Span::styled(
                format!("/{}", picker.filter),
                Style::new().fg(Color::Yellow),
            ),
            Span::styled(glyphs.caret, Style::new().fg(Color::Yellow)),
            Span::styled(
                if picker.many {
                    format!("  {} of {} marked", picker.chosen.len(), picker.items.len())
                } else {
                    format!("  {} to choose from", visible.len())
                },
                DIM,
            ),
        ]));
        if visible.is_empty() {
            lines.push(Line::from(Span::styled(
                format!("{:1$}nothing matches", "", LABEL + 1),
                DIM,
            )));
        }
        // The stretch of the list that has the cursor in it.
        let first = (picker.cursor + 1).saturating_sub(list_rows);
        for (i, (shown, value)) in visible.iter().enumerate().skip(first).take(list_rows) {
            let here = i == picker.cursor;
            let chosen = picker.is_chosen(value);
            let mark = match (picker.many, chosen) {
                (true, true) => "[x] ",
                (true, false) => "[ ] ",
                (false, _) => "",
            };
            let text = format!(
                "{:1$}{2} {mark}{3}",
                "",
                LABEL - 1,
                if here { ">" } else { " " },
                glyphs.truncate(shown, room.saturating_sub(mark.len() + 1))
            );
            let style = match (here, chosen) {
                (true, _) => Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                (false, true) => Style::new(),
                (false, false) => DIM,
            };
            lines.push(Line::from(Span::styled(text, style)));
        }
        lines
    };

    let mut lines: Vec<Line<'static>> = Vec::new();
    for field in fields {
        match field {
            Field::Kind => {
                // Too many for a row: the one that is set, where it is
                // among them, and under it what such a chart shows.
                let at = Kind::ALL
                    .iter()
                    .position(|kind| *kind == builder.kind)
                    .unwrap_or(0);
                let mut spans = vec![label(field, builder.label(field))];
                spans.extend(one_of(field, &[builder.kind.name()], 0));
                spans.push(Span::styled(
                    format!(" {} of {}, arrows change it", at + 1, Kind::ALL.len()),
                    DIM,
                ));
                lines.push(Line::from(spans));
                lines.push(Line::from(Span::styled(
                    format!("{:1$}{2}", "", LABEL + 1, builder.kind.what()),
                    DIM,
                )));
            }
            Field::Metrics => lines.extend(picker_lines(
                field,
                builder.label(field),
                &builder.metrics,
                "none yet",
            )),
            Field::Against => lines.extend(picker_lines(
                field,
                builder.label(field),
                &builder.against,
                "nothing to choose from",
            )),
            Field::By => lines.extend(picker_lines(
                field,
                builder.label(field),
                &builder.by,
                "nothing to choose from",
            )),
            Field::Value => {
                let names: Vec<&str> = Of::ALL.iter().map(|of| of.name()).collect();
                let at = Of::ALL
                    .iter()
                    .position(|of| *of == builder.value)
                    .unwrap_or(0);
                let mut spans = vec![label(field, "value")];
                spans.extend(one_of(field, &names, at));
                lines.push(Line::from(spans));
            }
            Field::Scale => {
                let mut spans = vec![label(field, "scale")];
                spans.extend(one_of(field, &["linear", "log"], usize::from(builder.log)));
                lines.push(Line::from(spans));
            }
            Field::Title => {
                let focused = builder.field == field;
                let mut spans = vec![label(field, "title")];
                if builder.title.is_empty() && !focused {
                    spans.push(Span::styled("after what it shows", DIM));
                } else {
                    spans.push(Span::raw(glyphs.truncate(&builder.title, room)));
                }
                if focused {
                    spans.push(Span::styled(glyphs.caret, Style::new().fg(Color::Yellow)));
                }
                lines.push(Line::from(spans));
            }
        }
    }
    let body = (area.height as usize).saturating_sub(3);
    lines.truncate(body);
    for (i, line) in lines.iter().enumerate() {
        buf.set_line(area.x, area.y + i as u16, line, width as u16);
    }

    // At the bottom: what is wrong, then what the keys do.
    let bottom = area.bottom();
    if let Some(problem) = &builder.problem {
        buf.set_stringn(
            area.x + 1,
            bottom.saturating_sub(3),
            problem,
            width.saturating_sub(1),
            Style::new().fg(Color::Red),
        );
    }
    let keys = [
        "tab next line   arrows choose   space mark",
        "enter keep it   esc leave   type to narrow",
    ];
    for (i, text) in keys.iter().enumerate() {
        buf.set_stringn(
            area.x + 1,
            bottom.saturating_sub(2) + i as u16,
            text,
            width.saturating_sub(1),
            DIM,
        );
    }
}

// ---------------------------------------------------------------------------
// Footer and help
// ---------------------------------------------------------------------------

fn draw_footer(buf: &mut Buffer, area: Rect, app: &App) {
    let glyphs = app.look.glyphs();
    if let Some(input) = app.input {
        let (label, value, hint) = match input {
            Input::Runs => ("filter runs", &app.run_filter, "enter keeps it"),
            Input::Metrics => ("filter metrics", &app.metric_filter, "enter keeps it"),
            Input::XAxis => (
                "draw against",
                &app.x_input,
                "step, time, a metric, or a config key for a point per run",
            ),
        };
        let line = Line::from(vec![
            Span::styled(format!(" {label}: "), Style::new().fg(Color::Yellow)),
            Span::raw(value.clone()),
            Span::styled(glyphs.caret, Style::new().fg(Color::Yellow)),
            Span::styled(
                format!(
                    "   {hint}{}esc {}",
                    glyphs.sep,
                    if input == Input::XAxis {
                        "cancels"
                    } else {
                        "clears it"
                    }
                ),
                DIM,
            ),
        ]);
        buf.set_line(area.x, area.y, &line, area.width);
        return;
    }
    // Something to say once: why the last key did nothing.
    if let Some(notice) = &app.notice {
        let text = format!(" {notice}");
        buf.set_stringn(
            area.x,
            area.y,
            text,
            area.width as usize,
            Style::new().fg(Color::Red),
        );
        return;
    }
    let sideways = format!("{}{}", glyphs.key_left, glyphs.key_right);
    let keys: Vec<(&str, &str)> = match (app.focus, app.tab) {
        (Focus::Runs, _) => vec![
            (glyphs.key_up_down, "run"),
            ("space", "pin to compare"),
            ("A", "pin all"),
            (glyphs.key_right, "open"),
            ("/", "filter"),
            ("tab", "view"),
            ("?", "help"),
            ("q", "quit"),
        ],
        // Inside one chart: along it, and in and out of it.
        (Focus::Main, Tab::Charts | Tab::System) if app.zoom => vec![
            (sideways.as_str(), "cursor"),
            ("+ -", "zoom"),
            ("0", "all of it"),
            (glyphs.key_up_down, "chart"),
            ("s", "smooth"),
            ("y", "log"),
            ("X", "x axis"),
            ("esc", "back"),
            ("?", "help"),
        ],
        // On a chart of the user's own: what can be done to it.
        (Focus::Main, Tab::Charts) if app.selected_mine().is_some() => vec![
            (glyphs.key_all_ways, "chart"),
            ("enter", "zoom"),
            ("e", "change"),
            ("D", "remove"),
            ("< >", "move"),
            ("y", "log"),
            ("a", "add chart"),
            ("s", "smooth"),
            ("?", "help"),
            ("q", "quit"),
        ],
        (Focus::Main, Tab::Charts) => vec![
            (glyphs.key_all_ways, "chart"),
            ("enter", "zoom"),
            ("a", "add chart"),
            ("s", "smooth"),
            ("y", "log"),
            ("x", "time"),
            ("X", "x axis"),
            ("d", "style"),
            ("/", "filter"),
            ("?", "help"),
            ("q", "quit"),
        ],
        (Focus::Main, Tab::System) => vec![
            (glyphs.key_all_ways, "chart"),
            ("enter", "zoom"),
            ("s", "smooth"),
            ("y", "log"),
            ("x", "time"),
            ("X", "x axis"),
            ("d", "style"),
            ("/", "filter"),
            ("?", "help"),
            ("q", "quit"),
        ],
        (Focus::Main, Tab::Weights) => vec![
            (glyphs.key_up_down, "tensor"),
            ("/", "filter"),
            (glyphs.key_left, "runs"),
            ("tab", "view"),
            ("?", "help"),
            ("q", "quit"),
        ],
        (Focus::Main, _) => vec![
            (glyphs.key_up_down, "scroll"),
            (glyphs.key_left, "runs"),
            ("tab", "view"),
            ("?", "help"),
            ("q", "quit"),
        ],
    };
    let mut spans = vec![Span::raw(" ")];
    for (key, action) in keys {
        spans.push(Span::styled(key.to_owned(), Style::new().fg(Color::Cyan)));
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
        ("A  c".into(), "pin every listed run; unpin every run"),
        ("tab  1-7".into(), "change view"),
        ("enter  z".into(), "zoom the selected chart, and back"),
        ("[ ]  pgup pgdn".into(), "previous and next page"),
        ("g G  home end".into(), "first and last"),
        ("s".into(), "smoothing: off, 0.6, 0.9, 0.97, 0.99"),
        ("y".into(), "logarithmic vertical axis"),
        ("x".into(), "plot against time instead of step"),
        (
            "X".into(),
            "plot against a metric, or a config key (a point per run)",
        ),
        (
            format!("{}  + -  0", arrows("← →", "h l")),
            "in a zoomed chart: cursor, zoom, all",
        ),
        (
            "a".into(),
            "add a chart of your own: bars, boxes, a heatmap ...",
        ),
        (
            "e  D  u".into(),
            "change or remove a chart of your own; put it back",
        ),
        ("< >".into(), "move a chart of your own"),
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
    let lines: Vec<Line<'_>> = keys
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glyphs::Look;

    /// What is in a cell, and whether its two colours are exchanged.
    fn cell(buf: &Buffer, x: u16, y: u16) -> (String, bool) {
        let cell = buf.cell((x, y)).expect("a cell of the buffer");
        (
            cell.symbol().to_owned(),
            cell.modifier.contains(Modifier::REVERSED),
        )
    }

    fn plain(symbol: &str) -> (String, bool) {
        (symbol.to_owned(), false)
    }

    fn exchanged(symbol: &str) -> (String, bool) {
        (symbol.to_owned(), true)
    }

    #[test]
    fn a_shape_is_filled_finer_than_its_cells() {
        let glyphs = Look::Blocks.glyphs();
        // Grown up from the bottom of two rows: sixteen steps of height.
        let mut buf = Buffer::empty(Rect::new(0, 0, 6, 2));
        let heights = [1.0, 0.5, 0.25, 0.0, 0.01, f64::NAN];
        fill_shape(&mut buf, 0, 0, 2, &heights, false, Color::Cyan, glyphs);
        let column = |x: u16| (cell(&buf, x, 0).0, cell(&buf, x, 1).0);
        assert_eq!(column(0), ("█".into(), "█".into()));
        assert_eq!(column(1), (" ".into(), "█".into()));
        assert_eq!(column(2), (" ".into(), "▄".into()));
        assert_eq!(column(3), (" ".into(), " ".into()));
        assert_eq!(column(4), (" ".into(), "▁".into()), "what is there shows");
        assert_eq!(column(5), (" ".into(), " ".into()));

        // Mirrored over four rows: two above the middle and two below. A
        // cell below is filled from the top: the cell that is empty to the
        // same height, with its colours exchanged.
        let mut buf = Buffer::empty(Rect::new(0, 0, 5, 4));
        let heights = [1.0, 0.75, 0.375, 0.25, 0.0];
        fill_shape(&mut buf, 0, 0, 4, &heights, true, Color::Cyan, glyphs);
        let column = |x: u16| [0, 1, 2, 3].map(|y| cell(&buf, x, y));
        assert_eq!(column(0), [plain("█"), plain("█"), plain("█"), plain("█")]);
        assert_eq!(
            column(1),
            [plain("▄"), plain("█"), plain("█"), exchanged("▄")]
        );
        assert_eq!(
            column(2),
            [plain(" "), plain("▆"), exchanged("▂"), plain(" ")]
        );
        assert_eq!(
            column(3),
            [plain(" "), plain("▄"), exchanged("▄"), plain(" ")]
        );
        assert_eq!(column(4), [plain(" "), plain(" "), plain(" "), plain(" ")]);

        // The ASCII style has whole cells: full ones, and a lighter one at
        // the edge of the shape. No colours are exchanged for it.
        let ascii = Look::Ascii.glyphs();
        let mut buf = Buffer::empty(Rect::new(0, 0, 4, 4));
        fill_shape(
            &mut buf,
            0,
            0,
            4,
            &[1.0, 0.5, 0.7, 0.05],
            true,
            Color::Cyan,
            ascii,
        );
        let column = |x: u16| [0, 1, 2, 3].map(|y| cell(&buf, x, y));
        assert_eq!(column(0), [plain("#"), plain("#"), plain("#"), plain("#")]);
        assert_eq!(column(1), [plain(" "), plain("#"), plain("#"), plain(" ")]);
        assert_eq!(column(2), [plain(":"), plain("#"), plain("#"), plain(":")]);
        assert_eq!(column(3), [plain(" "), plain(":"), plain(":"), plain(" ")]);

        // Asked to draw past the edge of the screen, it stops there.
        for look in [Look::Blocks, Look::Ascii] {
            for mirrored in [false, true] {
                let mut buf = Buffer::empty(Rect::new(0, 0, 3, 3));
                fill_shape(
                    &mut buf,
                    2,
                    1,
                    6,
                    &[1.0; 40],
                    mirrored,
                    Color::Cyan,
                    look.glyphs(),
                );
                fill_shape(
                    &mut buf,
                    0,
                    0,
                    1,
                    &[0.5; 2],
                    mirrored,
                    Color::Cyan,
                    look.glyphs(),
                );
                fill_shape(
                    &mut buf,
                    0,
                    0,
                    0,
                    &[0.5; 2],
                    mirrored,
                    Color::Cyan,
                    look.glyphs(),
                );
            }
        }
    }

    #[test]
    fn a_shape_is_thick_where_the_values_are() {
        let scale = Scale::of([0.0, 10.0].into_iter(), false).unwrap();
        // Forty values at one place and twenty at another.
        let mut values = vec![2.0; 40];
        values.extend(vec![8.0; 20]);
        let heights = thickness(&values, &scale, 50);
        assert_eq!(heights.len(), 50);
        let peak = heights
            .iter()
            .position(|height| (*height - 1.0).abs() < 1e-9)
            .unwrap();
        assert!((9..=11).contains(&peak), "thickest at {peak}");
        let second = heights[35..45].iter().copied().fold(0.0, f64::max);
        assert!((0.4..0.6).contains(&second), "half as many: {second}");
        assert!(heights[25] < 0.2, "and little between: {}", heights[25]);

        // One value is a bump where it is, wide enough to be seen.
        let one = thickness(&[5.0], &scale, 50);
        assert!((one[24] - 1.0).abs() < 0.05 || (one[25] - 1.0).abs() < 0.05);
        assert!(one.iter().filter(|height| **height > 0.3).count() >= 2);
        assert!(one[5] < 1e-6 && one[45] < 1e-6);

        // What is not a number is not there; nothing at all is flat.
        assert_eq!(thickness(&[5.0, f64::NAN, f64::INFINITY], &scale, 50), one);
        assert!(
            thickness(&[], &scale, 50)
                .iter()
                .all(|height| *height == 0.0)
        );
        assert!(thickness(&[1.0], &scale, 0).is_empty());

        // A scale with room at its ends still says where the values end.
        let wide = Scale::of([2.0, 4.0].into_iter(), false)
            .unwrap()
            .widened(0.25);
        assert_eq!((wide.lo, wide.hi, wide.ends), (1.5, 4.5, (2.0, 4.0)));
        let same = Scale::of([3.0].into_iter(), false).unwrap().widened(0.25);
        assert!(same.lo < 3.0 && same.hi > 3.0 && (same.place(3.0) - 0.5).abs() < 1e-9);
        let log = Scale::of([1.0, 100.0].into_iter(), true)
            .unwrap()
            .widened(0.5);
        assert!((log.lo - 0.1).abs() < 1e-9 && (log.hi - 1000.0).abs() < 1e-6);
    }
}
