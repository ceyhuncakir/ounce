//! Whole charts, rendered to text and read back.

use super::*;

fn line(points: Vec<(f64, f64)>) -> Line {
    Line::new(Color::Cyan, points)
}

fn chart(lines: &[Line], look: Look) -> Chart<'_> {
    Chart::new(lines, look)
}

fn rows_of(chart: &Chart<'_>, width: u16, height: u16) -> Vec<String> {
    chart_to_text(chart, width, height, false)
        .lines()
        .map(str::to_owned)
        .collect()
}

fn render(lines: &[Line], width: u16, height: u16, look: Look) -> Vec<String> {
    rows_of(&chart(lines, look), width, height)
}

/// The cells of the plot itself, for a chart that has a horizontal axis:
/// every row above that axis, from the column after the vertical axis to
/// the right edge.
fn plot_rows(rows: &[String], look: Look) -> Vec<Vec<char>> {
    let glyphs = look.glyphs();
    let (above, below) = rows.split_at(rows.len() - 2);
    let axis: Vec<char> = below[0].chars().collect();
    let origin = axis
        .iter()
        .position(|c| *c == glyphs.origin)
        .expect("a horizontal axis");
    above
        .iter()
        .map(|row| {
            let mut cells: Vec<char> = row.chars().skip(origin + 1).collect();
            cells.resize(axis.len() - origin - 1, ' ');
            cells
        })
        .collect()
}

fn inked(cells: &[char]) -> Vec<usize> {
    cells
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_whitespace())
        .map(|(i, _)| i)
        .collect()
}

fn decay() -> Vec<(f64, f64)> {
    (0..=200)
        .map(|i| (f64::from(i), 2.0 * (-f64::from(i) / 40.0).exp()))
        .collect()
}

fn wave() -> Vec<(f64, f64)> {
    (0..=60)
        .map(|i| {
            (
                f64::from(i),
                (f64::from(i) / 60.0 * std::f64::consts::TAU).sin(),
            )
        })
        .collect()
}

#[test]
fn the_line_style_draws_one_unbroken_stroke() {
    let rows = render(&[line(decay())], 44, 11, Look::Line);
    let expected = "\
2.0 ┤╮
    │╰╮
1.5 ┤ ╰─╮
    │   ╰╮
1.0 ┤    ╰─╮
    │      ╰──╮
0.5 ┤         ╰────╮
    │              ╰────────╮
0.0 ┤                       ╰───────────────
    └┬──────────────────┬──────────────────┬
     0                 100               200";
    assert_eq!(rows.join("\n"), expected);

    let rows = render(&[line(wave())], 44, 11, Look::Line);
    let expected = "
 1.0 ┤       ╭────╮
     │    ╭──╯    ╰─╮
 0.5 ┤  ╭─╯         ╰─╮
     │ ╭╯             ╰─╮
 0.0 ┤─╯                ╰╮                ╭─
     │                   ╰─╮             ╭╯
-0.5 ┤                     ╰╮          ╭─╯
     │                      ╰──╮     ╭─╯
-1.0 ┤                         ╰─────╯
     └┬──────────────────────────────┬──────
      0                             50";
    assert_eq!(rows.join("\n"), expected[1..]);
}

#[test]
fn the_ascii_style_draws_curves_the_way_people_do_by_hand() {
    let rows = render(&[line(wave())], 44, 11, Look::Ascii);
    let expected = r"
 1.0 +       .---._
     |    .-'      '.
 0.5 +  .'          '-.
     | /              '.
 0.0 +'                 '.                .-
     |                   '.              /
-0.5 +                     '.          .'
     |                      '-._     .'
-1.0 +                          '---'
     ++------------------------------+------
      0                             50";
    assert_eq!(rows.join("\n"), expected[1..]);

    let rows = render(&[line(decay())], 44, 11, Look::Ascii);
    let expected = r"
2.0 +.
    |'.
1.5 + '.
    |   \_
1.0 +     \_
    |       '._
0.5 +          '-._
    |              '----.________
0.0 +                            '----------
    ++------------------+------------------+
     0                 100               200";
    assert_eq!(rows.join("\n"), expected[1..]);
    // Not one character outside ASCII, axes and labels included.
    assert!(rows.iter().all(|row| row.is_ascii()));
}

#[test]
fn the_fine_styles_follow_the_same_curve_in_dots_and_blocks() {
    let braille = render(&[line(wave())], 44, 11, Look::Braille);
    let expected = "
 1.0 ┤       ⡠⠤⠤⠤⠤⡀
     │    ⢀⠔⠉     ⠈⠢⣀
 0.5 ┤  ⢀⠔⠁          ⠱⣀
     │ ⡠⠊              ⠣⡀
 0.0 ┤⠜                 ⠑⢄                 ⡠
     │                    ⠣⡀             ⢠⠒⠁
-0.5 ┤                     ⠈⢆          ⢀⡠⠃
     │                       ⠑⠢⡀     ⣀⠔⠁
-1.0 ┤                         ⠈⠒⠒⠔⠒⠊
     └┬──────────────────────────────┬──────
      0                             50";
    assert_eq!(braille.join("\n"), expected[1..]);

    let blocks = render(&[line(wave())], 44, 11, Look::Blocks);
    let expected = "
 1.0 ┤       🬭🬋🬋🬋🬭🬏
     │    🬞🬅🬂     🬁🬈🬭
 0.5 ┤  🬞🬅🬀          🬈🬭
     │ 🬭🬄              🬧
 0.0 ┤🬅                 🬈🬢                 🬖
     │                    🬧              🬞🬅
-0.5 ┤                     🬂🬢          🬞🬖🬀
     │                       🬈🬢🬏     🬭🬖🬀
-1.0 ┤                         🬁🬂🬋🬋🬋🬂
     └┬──────────────────────────────┬──────
      0                             50";
    assert_eq!(blocks.join("\n"), expected[1..]);
}

#[test]
fn every_style_draws_a_rising_line_from_bottom_left_to_top_right() {
    let points: Vec<(f64, f64)> = (0..=100).map(|i| (f64::from(i), f64::from(i))).collect();
    for look in Look::ALL {
        let glyphs = look.glyphs();
        let rows = render(&[line(points.clone())], 40, 12, look);
        assert_eq!(rows.len(), 12, "{look:?}");
        let plot = plot_rows(&rows, look);
        assert_eq!(plot.len(), 10, "{look:?}: {rows:#?}");
        // The rows the line crosses, top first, with the columns it covers
        // in each.
        let spans: Vec<(usize, usize, usize)> = plot
            .iter()
            .enumerate()
            .filter_map(|(row, cells)| {
                let ink = inked(cells);
                Some((row, *ink.first()?, *ink.last()?))
            })
            .collect();
        // Nearly all of them, with no row skipped on the way, and only ever
        // moving right as it climbs.
        assert!(spans.len() >= 8, "{look:?}: {rows:#?}");
        for pair in spans.windows(2) {
            assert_eq!(pair[0].0 + 1, pair[1].0, "{look:?}: {rows:#?}");
            assert!(
                pair[0].1 >= pair[1].1 && pair[0].2 >= pair[1].2,
                "{look:?}: {rows:#?}"
            );
        }
        // It starts in the first column, on the row labelled 0, and ends in
        // the last, on the row labelled 100.
        let (top, bottom) = (spans[0], spans[spans.len() - 1]);
        assert_eq!(bottom.1, 0, "{look:?}: {rows:#?}");
        assert_eq!(top.2, plot[0].len() - 1, "{look:?}: {rows:#?}");
        assert!(
            rows[top.0].starts_with(&format!("100 {}", glyphs.tick_y)),
            "{look:?}: {rows:#?}"
        );
        assert!(
            rows[bottom.0].starts_with(&format!("  0 {}", glyphs.tick_y)),
            "{look:?}: {rows:#?}"
        );
        // Axes and labels.
        assert!(
            rows[10].contains(glyphs.origin) && rows[10].contains(glyphs.tick_x),
            "{look:?}: {}",
            rows[10]
        );
        assert!(
            rows[11].contains('0') && rows[11].contains("50"),
            "{look:?}: {}",
            rows[11]
        );
        assert!(rows.iter().all(|r| !r.ends_with(' ')));
    }
}

#[test]
fn a_value_is_drawn_on_the_row_that_is_labelled_with_it() {
    // Level at 1 for the first half, at 3 for the second.
    let points: Vec<(f64, f64)> = (0..=40)
        .map(|i| (f64::from(i), if i < 20 { 1.0 } else { 3.0 }))
        .collect();
    for look in Look::ALL {
        let tick = look.glyphs().tick_y;
        let rows = render(&[line(points.clone())], 50, 14, look);
        let row_of = |label: &str| {
            rows.iter()
                .position(|r| r.starts_with(&format!("{label} {tick}")))
                .unwrap_or_else(|| panic!("{look:?} has no label {label}: {rows:#?}"))
        };
        let plot = plot_rows(&rows, look);
        let (low, high) = (row_of("1"), row_of("3"));
        assert!(high < low, "{look:?}: {rows:#?}");
        // The left end of the line is on the row of 1, the right end on
        // the row of 3.
        assert_eq!(inked(&plot[low]).first(), Some(&0), "{look:?}: {rows:#?}");
        let last = plot[high].len() - 1;
        assert_eq!(
            inked(&plot[high]).last(),
            Some(&last),
            "{look:?}: {rows:#?}"
        );
        // Labels are evenly spaced.
        let labelled: Vec<usize> = rows[..12]
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.starts_with(' '))
            .map(|(i, _)| i)
            .collect();
        assert!(labelled.len() >= 3, "{look:?}: {rows:#?}");
        let gaps: Vec<usize> = labelled.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.windows(2).all(|w| w[0] == w[1]), "{look:?}: {rows:#?}");
    }
}

#[test]
fn flat_single_point_and_empty_series_render_without_panicking() {
    for look in Look::ALL {
        let flat = render(&[line(vec![(0.0, 0.5), (10.0, 0.5)])], 30, 8, look);
        let plot = plot_rows(&flat, look);
        let with_ink: Vec<usize> = (0..plot.len())
            .filter(|&i| !inked(&plot[i]).is_empty())
            .collect();
        assert_eq!(
            with_ink.len(),
            1,
            "{look:?}: a flat line occupies one row: {flat:#?}"
        );
        assert!(
            (1..5).contains(&with_ink[0]),
            "{look:?}: and sits away from the edges: {flat:#?}"
        );
        assert_eq!(
            inked(&plot[with_ink[0]]).len(),
            plot[with_ink[0]].len(),
            "{look:?}: from edge to edge: {flat:#?}"
        );

        let single = render(&[line(vec![(5.0, 2.0)])], 30, 8, look);
        let ink: usize = plot_rows(&single, look)
            .iter()
            .map(|r| inked(r).len())
            .sum();
        assert_eq!(ink, 1, "{look:?}: {single:#?}");

        let empty = render(&[line(vec![])], 30, 8, look);
        assert!(empty.iter().any(|r| r.contains("no data")));
        let nans = render(
            &[line(vec![(0.0, f64::NAN), (1.0, f64::INFINITY)])],
            30,
            8,
            look,
        );
        assert!(nans.iter().any(|r| r.contains("no data")));
        let below_zero = [line(vec![(0.0, -1.0), (1.0, 0.0)])];
        let negative = Chart {
            log_y: true,
            ..chart(&below_zero, look)
        };
        assert!(
            rows_of(&negative, 30, 8)
                .iter()
                .any(|r| r.contains("no positive values"))
        );

        // Any size at all: nothing drawn, or something, but never a panic.
        for (w, h) in [(0, 0), (3, 1), (5, 5), (6, 2), (8, 2), (9, 3), (200, 3)] {
            render(&[line(vec![(0.0, 1.0), (1.0, 2.0)])], w, h, look);
            render(&[line(decay())], w, h, look);
        }
    }
}

#[test]
fn a_lone_point_is_drawn_as_a_point() {
    let single = render(&[line(vec![(5.0, 2.0)])], 30, 8, Look::Line);
    assert!(single.iter().any(|r| r.contains('•')), "{single:#?}");
    let single = render(&[line(vec![(5.0, 2.0)])], 30, 8, Look::Ascii);
    assert!(single.iter().any(|r| r.contains('*')), "{single:#?}");
}

#[test]
fn non_finite_points_are_skipped_and_do_not_distort_the_scale() {
    let points = vec![
        (0.0, 1.0),
        (1.0, f64::NAN),
        (2.0, f64::INFINITY),
        (3.0, 2.0),
    ];
    for look in Look::ALL {
        let rows = render(&[line(points.clone())], 40, 10, look);
        let tick = look.glyphs().tick_y;
        assert!(
            rows.iter().any(|r| r.contains(&format!("2.0 {tick}"))),
            "{look:?}: {rows:#?}"
        );
        assert!(
            rows.iter()
                .all(|r| !r.contains("inf") && !r.contains("nan"))
        );
        // The line carries on across the gap.
        let plot = plot_rows(&rows, look);
        let columns: std::collections::BTreeSet<usize> =
            plot.iter().flat_map(|r| inked(r)).collect();
        assert_eq!(columns.len(), plot[0].len().max(columns.len()), "{look:?}");
    }
}

#[test]
fn a_log_axis_labels_powers_of_ten() {
    let points: Vec<(f64, f64)> = (0..=60)
        .map(|i| (f64::from(i), 10f64.powf(-f64::from(i) / 10.0)))
        .collect();
    let log = |lines, look| Chart {
        log_y: true,
        ..chart(lines, look)
    };
    let lines = [line(points)];
    let labels = rows_of(&log(&lines, Look::Line), 50, 16).join("\n");
    for label in ["1 ┤", "0.01 ┤", "0.0001 ┤", "1e-6 ┤"] {
        assert!(labels.contains(label), "missing {label} in\n{labels}");
    }
    let labels = rows_of(&log(&lines, Look::Ascii), 50, 16).join("\n");
    for label in ["1 +", "0.01 +", "0.0001 +", "1e-6 +"] {
        assert!(labels.contains(label), "missing {label} in\n{labels}");
    }
    // Over a short range the in-between values are labelled too.
    let narrow: Vec<(f64, f64)> = (0..=40)
        .map(|i| (f64::from(i), 0.03 * 1.12f64.powi(i)))
        .collect();
    let lines = [line(narrow)];
    let labels = rows_of(&log(&lines, Look::Line), 50, 22).join("\n");
    for label in ["0.05 ┤", "0.1 ┤", "0.2 ┤", "0.5 ┤", "1 ┤", "2 ┤"] {
        assert!(labels.contains(label), "missing {label} in\n{labels}");
    }
    // And a range within one factor of two still gets labels.
    let tiny: Vec<(f64, f64)> = (0..=10)
        .map(|i| (f64::from(i), 3.0 + f64::from(i) * 0.05))
        .collect();
    let lines = [line(tiny)];
    let labels = rows_of(&log(&lines, Look::Line), 50, 12).join("\n");
    assert!(labels.matches('┤').count() >= 2, "{labels}");
}

#[test]
fn a_time_axis_uses_clock_friendly_ticks() {
    let points: Vec<(f64, f64)> = (0..=7200)
        .step_by(60)
        .map(|s| (f64::from(s), f64::from(s)))
        .collect();
    let timed = |lines| Chart {
        x_axis: XAxis::Time,
        ..chart(lines, Look::Line)
    };
    let lines = [line(points)];
    let rows = rows_of(&timed(&lines), 70, 10);
    let labels = rows.last().unwrap();
    assert!(
        labels.contains("30m") && labels.contains("1h") && labels.contains("2h"),
        "{labels}"
    );
    let short: Vec<(f64, f64)> = (0..=10)
        .map(|i| (f64::from(i) / 10.0, f64::from(i)))
        .collect();
    let lines = [line(short)];
    let rows = rows_of(&timed(&lines), 70, 10);
    assert!(
        rows.last().unwrap().contains("0.5s"),
        "{}",
        rows.last().unwrap()
    );
}

#[test]
fn a_million_points_render_quickly_and_none_of_them_is_hidden() {
    // Jumping between 0 and 1 a million times: denser than any screen.
    let points: Vec<(f64, f64)> = (0..1_000_000)
        .map(|i| (f64::from(i), if i % 2 == 0 { 0.0 } else { 1.0 }))
        .collect();
    let lines = [line(points)];
    for look in Look::ALL {
        let started = std::time::Instant::now();
        let rows = render(&lines, 60, 12, look);
        assert!(
            started.elapsed().as_secs_f64() < 2.0,
            "{look:?} took {:?}",
            started.elapsed()
        );
        let plot = plot_rows(&rows, look);
        let row_of = |label: &str| {
            rows.iter()
                .position(|r| r.trim_start().starts_with(label))
                .unwrap_or_else(|| panic!("{look:?}: no {label} in {rows:#?}"))
        };
        let (top, bottom) = (row_of("1.0"), row_of("0.0"));
        // The whole band between the two values is covered, in every column.
        for (i, row) in plot.iter().enumerate().take(bottom + 1).skip(top) {
            assert_eq!(
                inked(row).len(),
                row.len(),
                "{look:?}: row {i} of {rows:#?}"
            );
        }
        match look {
            // The fine styles fill it solid.
            Look::Braille => assert!(plot[top + 1].iter().all(|c| *c == '⣿'), "{rows:#?}"),
            Look::Blocks => assert!(plot[top + 1].iter().all(|c| *c == '█'), "{rows:#?}"),
            // The stroke styles draw the mean, with whiskers out to both
            // extremes.
            Look::Line | Look::Ascii => {
                let glyphs = look.glyphs();
                let middle = usize::midpoint(top, bottom);
                assert!(
                    plot[middle]
                        .iter()
                        .all(|c| *c == '─' || *c == '-' || *c == '_'),
                    "{look:?}: {rows:#?}"
                );
                assert!(
                    plot[top].iter().all(|c| *c == glyphs.whisker)
                        && plot[bottom].iter().all(|c| *c == glyphs.whisker),
                    "{look:?}: {rows:#?}"
                );
            }
        }
    }
}

#[test]
fn a_spike_between_columns_shows_as_a_whisker() {
    // Level at 1, with one point in a thousand at 9.
    let points: Vec<(f64, f64)> = (0..4000)
        .map(|i| (f64::from(i), if i == 2000 { 9.0 } else { 1.0 }))
        .collect();
    for (look, level, whisker) in [(Look::Line, '─', '┊'), (Look::Ascii, '-', ':')] {
        let rows = render(&[line(points.clone())], 60, 14, look);
        let plot = plot_rows(&rows, look);
        let whiskers: Vec<(usize, usize)> = plot
            .iter()
            .enumerate()
            .flat_map(|(r, row)| {
                row.iter()
                    .enumerate()
                    .filter(|(_, c)| **c == whisker)
                    .map(move |(c, _)| (r, c))
            })
            .collect();
        assert!(whiskers.len() >= 5, "{look:?}: {rows:#?}");
        // One column, reaching up from the line to the top.
        assert!(
            whiskers.iter().all(|(_, c)| *c == whiskers[0].1),
            "{rows:#?}"
        );
        assert!(whiskers.iter().any(|(r, _)| *r <= 1), "{rows:#?}");
        // The line itself stays level: the spike does not drag it up.
        let stroke: Vec<&Vec<char>> = plot.iter().filter(|r| r.contains(&level)).collect();
        assert_eq!(stroke.len(), 1, "{look:?}: {rows:#?}");
    }
}

#[test]
fn later_lines_win_cells_and_faint_lines_stay_underneath() {
    let lines = [
        Line::new(Color::Cyan, vec![(0.0, 0.0), (10.0, 0.0)]),
        Line::new(Color::Red, vec![(0.0, 0.0), (10.0, 0.0)]).faint(),
    ];
    for look in Look::ALL {
        let text = chart_to_text(&chart(&lines, look), 30, 8, true);
        assert!(
            text.contains("\x1b[36m"),
            "{look:?}: the solid line is on top: {text:?}"
        );
        assert!(
            !text.contains("\x1b[2;31m"),
            "{look:?}: the faint copy is fully covered"
        );
    }
    // Where they differ, the fine styles show the faint line dimmed ...
    let lines = [
        Line::new(Color::Red, vec![(0.0, 0.0), (10.0, 10.0)]).faint(),
        Line::new(Color::Cyan, vec![(0.0, 4.0), (10.0, 5.0)]),
    ];
    for look in [Look::Blocks, Look::Braille] {
        let text = chart_to_text(&chart(&lines, look), 30, 10, true);
        assert!(
            text.contains("\x1b[2;31m") && text.contains("\x1b[36m"),
            "{look:?}: {text:?}"
        );
        assert!(text.contains("10 ┤"), "{look:?}: {text}");
    }
    // ... and the stroke styles leave it out, axes included: the chart is
    // of the solid line alone.
    for look in [Look::Line, Look::Ascii] {
        let text = chart_to_text(&chart(&lines, look), 30, 10, true);
        assert!(!text.contains("31m"), "{look:?}: {text:?}");
        assert!(
            text.contains("5.0") && !text.contains("10 "),
            "{look:?}: {text}"
        );
    }
}

#[test]
fn guide_lines_stay_behind_the_curve() {
    let lines = [line(decay())];
    for look in Look::ALL {
        let glyphs = look.glyphs();
        let with_grid = Chart {
            grid: true,
            ..chart(&lines, look)
        };
        let plain = rows_of(&chart(&lines, look), 50, 12);
        let gridded = rows_of(&with_grid, 50, 12);
        let Some(guide) = glyphs.grid else {
            // Dashes behind a curve made of dashes: the ASCII style has none.
            assert_eq!(plain, gridded, "{look:?}");
            continue;
        };
        assert_ne!(plain, gridded, "{look:?}");
        // Guide lines only add to labelled rows, and only where the plain
        // chart is blank.
        for (before, after) in plain.iter().zip(&gridded) {
            let labelled = !before.starts_with(' ');
            let (before, after): (Vec<char>, Vec<char>) =
                (before.chars().collect(), after.chars().collect());
            for (i, c) in after.iter().enumerate() {
                match before.get(i) {
                    Some(b) if !b.is_whitespace() => assert_eq!(b, c, "{look:?}"),
                    _ => assert!(
                        c.is_whitespace() || (*c == guide && labelled),
                        "{look:?}: {c:?} in {after:?}"
                    ),
                }
            }
        }
        // They are dim, and the curve is not: the curve's colour is never
        // preceded by the code for dim.
        let text = chart_to_text(&with_grid, 50, 12, true);
        assert!(text.contains("\x1b[2;90m"), "{look:?}: {text:?}");
        assert!(
            text.contains("\x1b[36m") && !text.contains("\x1b[2;36m"),
            "{look:?}: {text:?}"
        );
    }
}

#[test]
fn markers_tell_lines_apart_without_colour() {
    for look in Look::ALL {
        let markers = look.glyphs().markers;
        // Three lines: two apart, and a third lying exactly on the second.
        let lines = [
            line((0..=50).map(|i| (f64::from(i), f64::from(i))).collect()).marked(Some(markers[0])),
            line(
                (0..=50)
                    .map(|i| (f64::from(i), 50.0 - f64::from(i)))
                    .collect(),
            )
            .marked(Some(markers[1])),
            line(
                (0..=50)
                    .map(|i| (f64::from(i), 50.0 - f64::from(i)))
                    .collect(),
            )
            .marked(Some(markers[2])),
        ];
        let rows = render(&lines, 60, 14, look);
        let text = rows.join("\n");
        let count = |marker: char| text.chars().filter(|c| *c == marker).count();
        for marker in &markers[..3] {
            assert!(
                (3..=6).contains(&count(*marker)),
                "{look:?}: {} of {marker:?} in\n{text}",
                count(*marker)
            );
        }
        assert_eq!(count(markers[3]), 0);
        // Each marker sits on its own line: the first line's markers climb
        // to the right, the others' fall.
        let places = |marker: char| -> Vec<(usize, usize)> {
            let mut found: Vec<(usize, usize)> = plot_rows(&rows, look)
                .iter()
                .enumerate()
                .flat_map(|(r, row)| {
                    row.iter()
                        .enumerate()
                        .filter(|(_, c)| **c == marker)
                        .map(move |(c, _)| (c, r))
                        .collect::<Vec<_>>()
                })
                .collect();
            found.sort_unstable();
            found
        };
        assert!(
            places(markers[0]).windows(2).all(|w| w[1].1 < w[0].1),
            "{look:?}:\n{text}"
        );
        for marker in &markers[1..3] {
            assert!(
                places(*marker).windows(2).all(|w| w[1].1 > w[0].1),
                "{look:?}:\n{text}"
            );
        }
        // Unmarked lines get none.
        let plain = render(&[line(decay())], 60, 14, look).join("\n");
        assert!(markers.iter().all(|m| !plain.contains(*m)), "{look:?}");
    }
}

#[test]
fn buffer_text_trims_blanks_and_groups_colour_runs() {
    let area = Rect::new(0, 0, 6, 2);
    let mut buf = Buffer::empty(area);
    buf.set_string(1, 0, "ab", Style::default().fg(Color::Red));
    buf.set_string(3, 0, "c", Style::default().fg(Color::Red));
    assert_eq!(buffer_to_text(&buf, false), " abc\n\n");
    assert_eq!(buffer_to_text(&buf, true), " \x1b[31mabc\x1b[0m\n\n");
}

#[test]
fn a_band_is_a_haze_behind_its_line() {
    // A level line at 5 with a band from 2 to 8 around it.
    let mean: Vec<(f64, f64)> = (0..=20).map(|i| (f64::from(i), 5.0)).collect();
    let band = vec![(0.0, 2.0, 8.0), (20.0, 2.0, 8.0)];
    let lines = [line(mean).with_band(band)];
    for look in Look::ALL {
        let glyphs = look.glyphs();
        let rows = render(&lines, 50, 16, look);
        let row_of = |label: &str| {
            rows.iter()
                .position(|r| r.starts_with(&format!("{label} {}", glyphs.tick_y)))
                .unwrap_or_else(|| panic!("{look:?}: no {label} in {rows:#?}"))
        };
        let plot = plot_rows(&rows, look);
        let (top, middle, bottom) = (row_of("8"), row_of("5"), row_of("2"));
        // Filled from edge to edge, although the band has only two points.
        for (i, row) in plot.iter().enumerate().take(bottom + 1).skip(top) {
            assert_eq!(inked(row).len(), row.len(), "{look:?} row {i}: {rows:#?}");
        }
        // Nothing above or below it, and the axis makes room for it.
        assert!(plot[..top].iter().all(|r| inked(r).is_empty()), "{look:?}");
        assert!(
            plot[bottom + 1..].iter().all(|r| inked(r).is_empty()),
            "{look:?}"
        );
        // The band is dim; the line through it is not.
        let text = chart_to_text(&chart(&lines, look), 50, 16, true);
        assert!(
            text.contains("\x1b[2;36m") && text.contains("\x1b[36m"),
            "{look:?}: {text:?}"
        );
        if !look.is_fine() {
            // The stroke styles dot the band in and draw the line over it.
            assert!(
                plot[top].iter().all(|c| *c == glyphs.whisker),
                "{look:?}: {rows:#?}"
            );
            assert!(
                plot[middle].iter().all(|c| *c == '─' || *c == '-'),
                "{look:?}"
            );
        }
    }
    // A band that narrows to nothing leaves just the line at that end.
    let wedge =
        [line(vec![(0.0, 5.0), (20.0, 5.0)]).with_band(vec![(0.0, 0.0, 10.0), (20.0, 5.0, 5.0)])];
    let rows = render(&wedge, 50, 16, Look::Line);
    let plot = plot_rows(&rows, Look::Line);
    let column = |c: usize| plot.iter().filter(|r| !r[c].is_whitespace()).count();
    assert!(column(0) > 8 && column(plot[0].len() - 1) == 1, "{rows:#?}");
    assert!((3..8).contains(&column(plot[0].len() / 2)), "{rows:#?}");
}

#[test]
fn points_in_no_order_are_marks_not_a_scribble() {
    // One point per run, in whatever order the runs come.
    let points = vec![(3.0, 1.0), (1.0, 4.0), (2.0, 2.0), (1.0, 3.0)];
    for look in Look::ALL {
        let mark = look.glyphs().markers[0];
        let lines = [line(points.clone()).scattered()];
        let rows = render(&lines, 40, 12, look);
        let plot = plot_rows(&rows, look);
        let marks: usize = plot.iter().flatten().filter(|c| **c == mark).count();
        let ink: usize = plot.iter().map(|r| inked(r).len()).sum();
        assert_eq!((marks, ink), (4, 4), "{look:?}: {rows:#?}");
        // Its own marker, when it has one.
        let lines = [line(points.clone()).scattered().marked(Some('#'))];
        let text = render(&lines, 40, 12, look).join("\n");
        assert_eq!(text.matches('#').count(), 4, "{look:?}");

        // Points on one spot say how many they are, rather than pass for one.
        let mut piled = vec![(1.0, 10.0), (9.0, 90.0)];
        piled.extend([(5.0, 50.0); 3]);
        let lines = [line(piled.clone()).scattered()];
        let rows = render(&lines, 40, 12, look);
        let plot: String = plot_rows(&rows, look).iter().flatten().collect();
        let seen: String = plot.chars().filter(|c| !c.is_whitespace()).collect();
        assert_eq!(
            seen.chars().filter(|c| *c == mark).count(),
            2,
            "{look:?}: {rows:#?}"
        );
        assert!(
            seen.contains('3') && seen.chars().count() == 3,
            "{look:?}: {rows:#?}"
        );
        piled.extend([(5.0, 50.0); 20]);
        let rows = render(&[line(piled).scattered()], 40, 12, look);
        let plot: String = plot_rows(&rows, look).iter().flatten().collect();
        assert!(
            plot.contains('+'),
            "{look:?}: more than nine is many: {rows:#?}"
        );
    }
}

#[test]
fn a_stretch_of_the_axis_can_be_pinned() {
    let points: Vec<(f64, f64)> = (0..=100).map(|i| (f64::from(i), f64::from(i))).collect();
    let lines = [line(points)];
    for look in Look::ALL {
        let pinned = Chart {
            x_range: Some((40.0, 60.0)),
            ..chart(&lines, look)
        };
        let rows = rows_of(&pinned, 50, 12);
        // The horizontal axis is the stretch asked for ...
        let labels = rows.last().unwrap();
        assert!(
            labels.contains("40") && labels.contains("60"),
            "{look:?}: {labels}"
        );
        assert!(
            !labels.contains("100") && !labels.contains(" 0 "),
            "{look:?}: {labels}"
        );
        // ... and the vertical one fits what lies inside it.
        let left: Vec<&str> = rows[..10]
            .iter()
            .filter_map(|r| r.split_whitespace().next())
            .collect();
        assert!(
            left.contains(&"60") && left.contains(&"40"),
            "{look:?}: {rows:#?}"
        );
        assert!(
            !left.contains(&"100") && !left.contains(&"0"),
            "{look:?}: {rows:#?}"
        );
        // Wider than the data: the axis still goes where it was told.
        let wide = Chart {
            x_range: Some((0.0, 400.0)),
            ..chart(&lines, look)
        };
        let rows = rows_of(&wide, 50, 12);
        assert!(rows.last().unwrap().contains("400"), "{look:?}: {rows:#?}");
        let plot = plot_rows(&rows, look);
        let rightmost = plot
            .iter()
            .filter_map(|r| inked(r).last().copied())
            .max()
            .unwrap();
        assert!(rightmost <= plot[0].len() / 4 + 1, "{look:?}: {rows:#?}");
        // A stretch with nothing in it says so.
        let empty = Chart {
            x_range: Some((500.0, 600.0)),
            ..chart(&lines, look)
        };
        assert!(
            rows_of(&empty, 50, 12)
                .iter()
                .any(|r| r.contains("nothing in this stretch"))
        );
    }
}

#[test]
fn a_log_horizontal_axis_and_named_positions() {
    // Learning rates a factor of ten apart land the same distance apart.
    let points = vec![(0.001, 1.0), (0.01, 2.0), (0.1, 3.0), (1.0, 4.0)];
    let lines = [line(points).scattered()];
    let logged = Chart {
        x_axis: XAxis::Value,
        log_x: true,
        ..chart(&lines, Look::Ascii)
    };
    let rows = rows_of(&logged, 64, 12);
    let labels = rows.last().unwrap();
    for label in ["0.001", "0.01", "0.1", "1"] {
        assert!(labels.contains(label), "missing {label} in {labels}");
    }
    let plot = plot_rows(&rows, Look::Ascii);
    let mut columns: Vec<usize> = plot.iter().flat_map(|r| inked(r)).collect();
    columns.sort_unstable();
    let gaps: Vec<usize> = columns.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(gaps.iter().all(|g| g.abs_diff(gaps[0]) <= 1), "{gaps:?}");
    // Nothing positive to show on it.
    let below = [line(vec![(-1.0, 1.0), (0.0, 2.0)]).scattered()];
    let nothing = Chart {
        log_x: true,
        ..chart(&below, Look::Ascii)
    };
    assert!(
        rows_of(&nothing, 40, 10)
            .iter()
            .any(|r| r.contains("no positive values"))
    );

    // Categories: a name under each position, with room on either side.
    let names = ["adam".to_owned(), "sgd".to_owned(), "lion".to_owned()];
    let lines = [line(vec![(0.0, 1.0), (1.0, 3.0), (2.0, 2.0), (0.0, 1.5)]).scattered()];
    let named = Chart {
        x_axis: XAxis::Value,
        x_names: &names,
        ..chart(&lines, Look::Line)
    };
    let rows = rows_of(&named, 62, 12);
    let labels = rows.last().unwrap();
    let at = |name: &str| {
        labels
            .find(name)
            .unwrap_or_else(|| panic!("{name} in {labels}"))
    };
    assert!(at("adam") < at("sgd") && at("sgd") < at("lion"), "{labels}");
    assert!(
        at("adam") > 8 && at("lion") + 8 <= 62,
        "not on the edges: {labels}"
    );
    // A plain number axis has plain numbers, without a unit.
    let plain = Chart {
        x_axis: XAxis::Value,
        ..chart(&lines, Look::Line)
    };
    let labels = rows_of(&plain, 62, 12).pop().unwrap();
    assert!(labels.contains("0.5") && labels.contains("1.5"), "{labels}");
}

#[test]
fn a_cursor_is_a_dotted_line_from_top_to_bottom() {
    let points: Vec<(f64, f64)> = (0..=100).map(|i| (f64::from(i), 50.0)).collect();
    let lines = [line(points)];
    for look in Look::ALL {
        let whisker = look.glyphs().whisker;
        let with_cursor = Chart {
            cursor: Some(25.0),
            ..chart(&lines, look)
        };
        let rows = rows_of(&with_cursor, 46, 12);
        let plot = plot_rows(&rows, look);
        let columns: std::collections::BTreeSet<usize> = plot
            .iter()
            .flat_map(|r| {
                r.iter()
                    .enumerate()
                    .filter(|(_, c)| **c == whisker)
                    .map(|(i, _)| i)
            })
            .collect();
        assert_eq!(columns.len(), 1, "{look:?}: {rows:#?}");
        let column = *columns.first().unwrap();
        let width = plot[0].len();
        assert!(
            column.abs_diff(width / 4) <= 1,
            "{look:?}: column {column} of {width}"
        );
        // Every row but the one the line itself is on.
        let marked = plot.iter().filter(|r| r[column] == whisker).count();
        assert_eq!(marked, plot.len() - 1, "{look:?}: {rows:#?}");
        // Outside what is shown, there is no cursor to draw.
        let off = Chart {
            cursor: Some(500.0),
            ..chart(&lines, look)
        };
        assert_eq!(rows_of(&off, 46, 12), render(&lines, 46, 12, look));
    }
}

#[test]
fn the_axes_say_what_they_are_of() {
    let lines = [line(decay())];
    // The numbers under a chart, and what is written down its side: the
    // letters that begin its rows above the horizontal axis.
    let side = |rows: &[String], below: usize| -> String {
        rows[..rows.len() - below]
            .iter()
            .filter_map(|row| row.chars().next())
            .filter(|c| c.is_alphabetic())
            .collect()
    };
    for look in [Look::Line, Look::Ascii, Look::Blocks, Look::Braille] {
        let plain = rows_of(&chart(&lines, look), 60, 14);
        let named = rows_of(
            &Chart {
                x_label: "step",
                y_label: "loss",
                ..chart(&lines, look)
            },
            60,
            14,
        );
        // What the horizontal axis is of stands before its numbers, like
        // the heading of a row. It is given the room: the numbers of this
        // chart's other axis are one character wide.
        let numbers = named.last().unwrap();
        let written: Vec<&str> = numbers.split_whitespace().collect();
        assert!(numbers.starts_with("step "), "{look:?}: {named:#?}");
        assert_eq!(written[1], "0", "{look:?}: {numbers}");
        assert_eq!(written.last(), Some(&"200"), "{look:?}: {numbers}");
        // What the vertical axis is of goes down the side, a character to
        // a row, and the chart keeps its height.
        assert_eq!(side(&plain, 2), "", "{look:?}: {plain:#?}");
        assert_eq!(side(&named, 2), "loss", "{look:?}: {named:#?}");
        assert_eq!(named.len(), plain.len());
        if look == Look::Ascii {
            assert!(named.iter().all(|row| row.is_ascii()), "{named:#?}");
        }

        // With rows to spare it gets one of its own, in the middle.
        let apart = rows_of(
            &Chart {
                x_label: "learning_rate",
                x_label_apart: true,
                y_label: "loss",
                ..chart(&lines, look)
            },
            60,
            14,
        );
        assert_eq!(apart.len(), 14);
        let name = apart.last().unwrap();
        assert_eq!(name.trim(), "learning_rate", "{look:?}: {apart:#?}");
        let (before, after) = (name.len() - name.trim_start().len(), 60 - name.len());
        assert!(before.abs_diff(after) <= 8, "in the middle: {name:?}");
        assert!(apart[12].trim_start().starts_with('0') && apart[12].ends_with("200"));
        assert_eq!(side(&apart, 3), "loss");
    }

    let look = Look::Line;
    let named = |name: &'static str, apart: bool, width: u16, height: u16| {
        rows_of(
            &Chart {
                x_label: name,
                x_label_apart: apart,
                ..chart(&lines, look)
            },
            width,
            height,
        )
    };
    // Too long to stand before the numbers, a name stands after them where
    // they end short of the edge. Where they do not, the numbers stay and
    // the name goes.
    let short = [line(
        (0..=45).map(|i| (f64::from(i), f64::from(i))).collect(),
    )];
    let after = rows_of(
        &Chart {
            x_label: "learning_rate",
            ..chart(&short, look)
        },
        200,
        14,
    );
    let numbers = after.last().unwrap();
    assert!(numbers.ends_with(" learning_rate"), "{after:#?}");
    assert!(numbers.contains(" 40 "), "{numbers}");
    assert_eq!(
        named("learning_rate", false, 60, 14),
        rows_of(&chart(&lines, look), 60, 14)
    );
    // A chart without rows to spare keeps the name beside the numbers.
    let low = named("step", true, 60, 7);
    assert!(low.last().unwrap().starts_with("step  0 "), "{low:#?}");
    // Without a horizontal axis there are no numbers to put a name beside.
    let flat = named("step", true, 60, 4);
    assert!(flat.iter().all(|row| !row.contains("step")), "{flat:#?}");

    // A chart that is not tall enough for the whole name down its side,
    // or a name whose characters are wider than a cell, goes without.
    for (name, height) in [("a/very/long/metric/name", 14), ("loss", 5), ("損失", 14)] {
        let without = rows_of(&chart(&lines, look), 60, height);
        let with = rows_of(
            &Chart {
                y_label: name,
                ..chart(&lines, look)
            },
            60,
            height,
        );
        assert_eq!(with, without, "{name} at {height} rows");
    }
}
