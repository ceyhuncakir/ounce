//! Charts the user puts together in the dashboard: what they are, where
//! they are kept, and the form they are made in.
//!
//! The dashboard draws one chart per metric by itself. These are the ones
//! it cannot guess: two metrics on one chart, the runs side by side as bars
//! or boxes, a metric against a setting or by two of them. They are kept in
//! `charts.json` in the store, so that they are there the next time, for
//! whoever opens that store.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cli::Agg;
use crate::commands::plot::XKind;

/// The file in a store that keeps the charts.
pub(crate) const FILE: &str = "charts.json";

/// What a chart is made of.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Kind {
    /// Curves: one for each metric of each run on the charts.
    #[default]
    Lines,
    /// One curve for the runs on the charts together: their mean, with the
    /// range they span behind it. One for each value of a setting, if asked.
    Bands,
    /// One bar for each listed run: a value of one metric.
    Bars,
    /// How a value of one metric spreads over the listed runs: lowest,
    /// quartiles and highest, for each value of a setting.
    Boxes,
    /// The same spread as a shape: thick where the runs lie close together.
    Violins,
    /// Points: a metric against another, or against a setting of the runs.
    Points,
    /// A value of one metric by two settings: a cell for each pair.
    Heatmap,
    /// How often a metric took each of its values, for each run on the
    /// charts.
    Histogram,
    /// The same as a smooth curve, the runs one above the other.
    Density,
    /// The share of the listed runs whose value is at or below each value.
    Cumulative,
}

impl Kind {
    pub(crate) const ALL: [Self; 10] = [
        Self::Lines,
        Self::Bands,
        Self::Bars,
        Self::Boxes,
        Self::Violins,
        Self::Points,
        Self::Heatmap,
        Self::Histogram,
        Self::Density,
        Self::Cumulative,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Lines => "lines",
            Self::Bands => "bands",
            Self::Bars => "bars",
            Self::Boxes => "boxes",
            Self::Violins => "violins",
            Self::Points => "points",
            Self::Heatmap => "heatmap",
            Self::Histogram => "histogram",
            Self::Density => "density",
            Self::Cumulative => "cumulative",
        }
    }

    /// What such a chart shows, in a line.
    pub(crate) fn what(self) -> &'static str {
        match self {
            Self::Lines => "one or more metrics as curves",
            Self::Bands => "the mean of the runs and their range",
            Self::Bars => "a bar for each run",
            Self::Boxes => "how the runs spread, by a setting",
            Self::Violins => "the shape of that spread",
            Self::Points => "a metric against a setting or metric",
            Self::Heatmap => "a metric by two settings",
            Self::Histogram => "how often a metric took each value",
            Self::Density => "the same, as a smooth curve",
            Self::Cumulative => "the share of runs at or below a value",
        }
    }

    /// Whether the chart is of a value of each run, one of last, lowest,
    /// highest and mean.
    pub(crate) fn takes_value(self) -> bool {
        matches!(
            self,
            Self::Bars | Self::Boxes | Self::Violins | Self::Heatmap | Self::Cumulative
        )
    }

    /// Whether the runs can be grouped by a setting, without having to be.
    pub(crate) fn groups(self) -> bool {
        matches!(
            self,
            Self::Bands | Self::Boxes | Self::Violins | Self::Cumulative
        )
    }
}

/// Which value of a run a bar stands for.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Of {
    #[default]
    Last,
    Min,
    Max,
    Mean,
}

impl Of {
    pub(crate) const ALL: [Self; 4] = [Self::Last, Self::Min, Self::Max, Self::Mean];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Last => "last",
            Self::Min => "min",
            Self::Max => "max",
            Self::Mean => "mean",
        }
    }

    pub(crate) fn agg(self) -> Agg {
        match self {
            Self::Last => Agg::Last,
            Self::Min => Agg::Min,
            Self::Max => Agg::Max,
            Self::Mean => Agg::Mean,
        }
    }
}

fn step() -> String {
    "step".to_owned()
}

/// One chart of the user's.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Custom {
    pub kind: Kind,
    /// The metrics on it: any number for lines, one for bars and points.
    pub metrics: Vec<String>,
    /// What lines and points are drawn against, written as `ounce plot -x`
    /// takes it: `step`, `time`, `metric:NAME` or `config:KEY`.
    #[serde(default = "step")]
    pub against: String,
    /// What a bar stands for.
    #[serde(default)]
    pub value: Of,
    /// The setting that groups the runs: one band or one box for each of
    /// its values, or the rows of a heatmap. Empty: the runs together.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub by: String,
    /// A logarithmic scale for the values.
    #[serde(default)]
    pub log: bool,
    /// What the user called it. Empty: it is called after what it shows.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub title: String,
}

impl Custom {
    /// What the chart is drawn against.
    pub(crate) fn x(&self) -> XKind {
        // A cumulative curve runs along the values of its own metric.
        if self.kind == Kind::Cumulative {
            return XKind::Metric(self.metrics.first().cloned().unwrap_or_default());
        }
        if let Some(name) = self.against.strip_prefix("metric:") {
            XKind::Metric(name.to_owned())
        } else if let Some(key) = self.against.strip_prefix("config:") {
            XKind::Config(key.to_owned())
        } else if self.against == "time" {
            XKind::Time
        } else {
            XKind::Step
        }
    }

    /// What it is called on the screen.
    pub(crate) fn name(&self) -> String {
        if !self.title.trim().is_empty() {
            return self.title.trim().to_owned();
        }
        let metrics = self.metrics.join(", ");
        let by = self.by.as_str();
        match (self.kind, self.x()) {
            (Kind::Bars, _) => format!("{metrics} by run"),
            (Kind::Boxes, _) if by.is_empty() => format!("{metrics} across runs"),
            (Kind::Boxes, _) => format!("{metrics} by {by}"),
            (Kind::Violins, _) if by.is_empty() => format!("{metrics} across runs, shape"),
            (Kind::Violins, _) => format!("{metrics} by {by}, shape"),
            (Kind::Cumulative, _) if by.is_empty() => format!("{metrics}, share of runs"),
            (Kind::Cumulative, _) => format!("{metrics}, share of runs by {by}"),
            (Kind::Density, _) => format!("{metrics}, density"),
            (Kind::Bands, _) if by.is_empty() => format!("{metrics}, mean of runs"),
            (Kind::Bands, _) => format!("{metrics}, mean by {by}"),
            (Kind::Heatmap, XKind::Config(across)) => format!("{metrics} by {across} and {by}"),
            (Kind::Histogram, _) => format!("{metrics}, how often"),
            (_, XKind::Metric(other)) => format!("{metrics} against {other}"),
            (_, XKind::Config(key)) => format!("{metrics} against {key}"),
            (Kind::Points, _) => format!("{metrics} as points"),
            _ => metrics,
        }
    }

    /// Whether a word typed as a filter finds this chart.
    pub(crate) fn matches(&self, needle: &str) -> bool {
        let needle = needle.to_lowercase();
        self.name().to_lowercase().contains(&needle)
            || self
                .metrics
                .iter()
                .any(|metric| metric.to_lowercase().contains(&needle))
    }
}

/// The charts of a store.
#[derive(Debug, Default)]
pub(crate) struct Board {
    pub charts: Vec<Custom>,
    /// Charts in the file that this build does not understand, such as a
    /// kind a later version added. Kept, and written back as they were.
    foreign: Vec<Value>,
    path: PathBuf,
    /// Why the file could not be read, when it could not.
    pub problem: Option<String>,
}

#[derive(Serialize, Deserialize, Default)]
struct Saved {
    #[serde(default)]
    charts: Vec<Value>,
}

impl Board {
    /// The charts kept in the store at `root`. A store without any, or with
    /// a file that cannot be read, has none; the dashboard opens either way.
    pub(crate) fn load(root: &Path) -> Self {
        let mut board = Self {
            path: root.join(FILE),
            ..Self::default()
        };
        let bytes = match fs::read(&board.path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return board,
            Err(e) => {
                board.problem = Some(format!("{FILE} cannot be read: {e}"));
                return board;
            }
        };
        match serde_json::from_slice::<Saved>(&bytes) {
            Ok(saved) => {
                for chart in saved.charts {
                    match serde_json::from_value::<Custom>(chart.clone()) {
                        Ok(custom) if !custom.metrics.is_empty() => board.charts.push(custom),
                        _ => board.foreign.push(chart),
                    }
                }
            }
            Err(e) => board.problem = Some(format!("{FILE} is not what ounce wrote: {e}")),
        }
        board
    }

    /// Write the charts back, so that a reader sees the old file or the new
    /// one. A file that could not be read is set aside first, not lost.
    pub(crate) fn save(&mut self) -> io::Result<()> {
        if self.problem.take().is_some() {
            let aside = self.path.with_extension("json.unreadable");
            let _ = fs::rename(&self.path, aside);
        }
        let mut charts: Vec<Value> = self
            .charts
            .iter()
            .map(|chart| serde_json::to_value(chart).unwrap_or(Value::Null))
            .collect();
        charts.extend(self.foreign.iter().cloned());
        let mut bytes = serde_json::to_vec_pretty(&Saved { charts })?;
        bytes.push(b'\n');
        let tmp = self
            .path
            .with_file_name(format!(".{FILE}.{}.tmp", std::process::id()));
        fs::write(&tmp, bytes)?;
        fs::rename(&tmp, &self.path).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
    }
}

// ---------------------------------------------------------------------------
// The form
// ---------------------------------------------------------------------------

/// A list to choose from, narrowed by typing.
#[derive(Clone, Debug, Default)]
pub(crate) struct Picker {
    /// What can be chosen: what is shown, and what it stands for.
    pub items: Vec<(String, String)>,
    /// What is chosen, in the order it was chosen.
    pub chosen: Vec<String>,
    /// Several can be chosen, with the space bar. Where only one can, it is
    /// the one the cursor is on.
    pub many: bool,
    /// The place of the cursor among the items the filter lets through.
    pub cursor: usize,
    pub filter: String,
}

impl Picker {
    fn new(items: Vec<(String, String)>, chosen: Vec<String>, many: bool) -> Self {
        // Only what is there to be chosen.
        let chosen = chosen
            .into_iter()
            .filter(|value| items.iter().any(|(_, v)| v == value))
            .collect();
        let mut picker = Self {
            items,
            chosen,
            many,
            cursor: 0,
            filter: String::new(),
        };
        if !many {
            picker.chosen.truncate(1);
            match picker.chosen.first() {
                // Start on what is chosen.
                Some(value) => {
                    picker.cursor = picker
                        .visible()
                        .iter()
                        .position(|(_, v)| v == value)
                        .unwrap_or(0);
                }
                None => picker.follow(),
            }
        }
        picker
    }

    /// The items that the filter lets through.
    pub(crate) fn visible(&self) -> Vec<&(String, String)> {
        let needle = self.filter.to_lowercase();
        self.items
            .iter()
            .filter(|(label, _)| needle.is_empty() || label.to_lowercase().contains(&needle))
            .collect()
    }

    pub(crate) fn is_chosen(&self, value: &str) -> bool {
        self.chosen.iter().any(|chosen| chosen == value)
    }

    /// What is shown for what is chosen.
    pub(crate) fn chosen_labels(&self) -> Vec<&str> {
        self.chosen
            .iter()
            .filter_map(|value| {
                self.items
                    .iter()
                    .find(|(_, v)| v == value)
                    .map(|(label, _)| label.as_str())
            })
            .collect()
    }

    /// Where one is chosen: it is the one under the cursor.
    fn follow(&mut self) {
        if self.many {
            return;
        }
        let under = self.visible().get(self.cursor).map(|(_, v)| v.clone());
        if let Some(value) = under {
            self.chosen = vec![value];
        }
    }

    fn toggle(&mut self) {
        let Some(value) = self.visible().get(self.cursor).map(|(_, v)| v.clone()) else {
            return;
        };
        match self.chosen.iter().position(|chosen| *chosen == value) {
            Some(at) if self.many => {
                self.chosen.remove(at);
            }
            Some(_) => {}
            None if self.many => self.chosen.push(value),
            None => self.chosen = vec![value],
        }
    }

    /// Take a key. Says whether the key was for the list; an arrow that
    /// would leave it at either end is not.
    fn key(&mut self, code: KeyCode) -> bool {
        let count = self.visible().len();
        match code {
            KeyCode::Up if self.cursor > 0 => self.cursor -= 1,
            KeyCode::Down if self.cursor + 1 < count => self.cursor += 1,
            KeyCode::Char(' ') => self.toggle(),
            KeyCode::Char(c) => {
                self.filter.push(c);
                self.cursor = 0;
            }
            KeyCode::Backspace if !self.filter.is_empty() => {
                self.filter.pop();
                self.cursor = 0;
            }
            _ => return false,
        }
        self.follow();
        true
    }
}

/// A line of the form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Field {
    Kind,
    Metrics,
    Against,
    By,
    Value,
    Scale,
    Title,
}

/// What a key did to the form.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// It goes on.
    Open,
    /// The user left it.
    Cancelled,
    /// A chart was made.
    Made(Custom),
}

/// The form a chart is put together in.
#[derive(Clone, Debug)]
pub(crate) struct Builder {
    /// The place of the chart being changed; `None` for a new one.
    pub editing: Option<usize>,
    pub kind: Kind,
    pub metrics: Picker,
    pub against: Picker,
    /// The setting that groups the runs.
    pub by: Picker,
    pub value: Of,
    pub log: bool,
    pub title: String,
    pub field: Field,
    /// Why the form could not be taken as it is.
    pub problem: Option<String>,
    /// Every metric the listed runs have, and every setting.
    names: Vec<String>,
    settings: Vec<String>,
}

impl Builder {
    /// A form for a new chart, or to change `from`, over the metrics and
    /// settings that the listed runs have.
    pub(crate) fn new(
        names: Vec<String>,
        settings: Vec<String>,
        from: Option<(usize, &Custom)>,
        suggest: Option<&str>,
    ) -> Self {
        let (editing, chart) = match from {
            Some((at, chart)) => (Some(at), chart.clone()),
            None => (
                None,
                Custom {
                    kind: Kind::Lines,
                    // Begin with the chart the cursor was on, when there
                    // was one: adding to it is the commonest wish.
                    metrics: suggest.map(str::to_owned).into_iter().collect(),
                    against: step(),
                    by: String::new(),
                    value: Of::Last,
                    log: false,
                    title: String::new(),
                },
            ),
        };
        let mut builder = Self {
            editing,
            kind: chart.kind,
            metrics: Picker::default(),
            against: Picker::default(),
            by: Picker::default(),
            value: chart.value,
            log: chart.log,
            title: chart.title.clone(),
            field: Field::Kind,
            problem: None,
            names,
            settings,
        };
        builder.metrics = Picker::new(
            builder
                .names
                .iter()
                .map(|name| (name.clone(), name.clone()))
                .collect(),
            chart.metrics.clone(),
            chart.kind == Kind::Lines,
        );
        builder.against = builder.against_for(chart.kind, Some(&chart.against));
        builder.by = builder.by_for(chart.kind, Some(&chart.by));
        builder
    }

    /// What a chart of this kind can be drawn against, with `wanted` chosen
    /// if it is among them.
    fn against_for(&self, kind: Kind, wanted: Option<&str>) -> Picker {
        let metrics = self
            .names
            .iter()
            .map(|name| (name.clone(), format!("metric:{name}")));
        let steps = [("step", "step"), ("time", "time")]
            .into_iter()
            .map(|(label, value)| (label.to_owned(), value.to_owned()));
        let settings = self
            .settings
            .iter()
            .map(|key| (format!("{key} (a setting)"), format!("config:{key}")));
        let items: Vec<(String, String)> = match kind {
            Kind::Bars
            | Kind::Boxes
            | Kind::Violins
            | Kind::Histogram
            | Kind::Density
            | Kind::Cumulative => Vec::new(),
            Kind::Lines => steps.chain(metrics).collect(),
            Kind::Bands => steps.collect(),
            // One point per run against a setting, or the points of each
            // run against another of its metrics.
            Kind::Points => settings.chain(metrics).collect(),
            // The columns: the values of a setting.
            Kind::Heatmap => settings.collect(),
        };
        let chosen = wanted
            .filter(|wanted| items.iter().any(|(_, value)| value == wanted))
            .map(str::to_owned);
        Picker::new(items, chosen.into_iter().collect(), false)
    }

    /// The settings a chart of this kind can group the runs by, with
    /// `wanted` chosen if it is among them.
    fn by_for(&self, kind: Kind, wanted: Option<&str>) -> Picker {
        let settings = self.settings.iter().map(|key| (key.clone(), key.clone()));
        let items: Vec<(String, String)> = match kind {
            // Grouping is offered, not asked for.
            _ if kind.groups() => {
                std::iter::once(("nothing: the runs together".to_owned(), String::new()))
                    .chain(settings)
                    .collect()
            }
            // The rows: the values of another setting.
            Kind::Heatmap => settings.collect(),
            _ => Vec::new(),
        };
        let chosen = wanted
            .filter(|wanted| items.iter().any(|(_, value)| value == wanted))
            .map(str::to_owned);
        Picker::new(items, chosen.into_iter().collect(), false)
    }

    /// The lines this form has, for the kind of chart it is set to.
    pub(crate) fn fields(&self) -> Vec<Field> {
        let mut fields = vec![Field::Kind, Field::Metrics];
        match self.kind {
            Kind::Lines | Kind::Points => fields.push(Field::Against),
            Kind::Bands | Kind::Heatmap => fields.extend([Field::Against, Field::By]),
            Kind::Boxes | Kind::Violins | Kind::Cumulative => fields.push(Field::By),
            Kind::Bars | Kind::Histogram | Kind::Density => {}
        }
        if self.kind.takes_value() {
            fields.push(Field::Value);
        }
        fields.extend([Field::Scale, Field::Title]);
        fields
    }

    /// What a line of the form is called, for the kind of chart it is set
    /// to: the same setting is "across" a heatmap and "against" for points.
    pub(crate) fn label(&self, field: Field) -> &'static str {
        match (field, self.kind) {
            (Field::Kind, _) => "kind",
            (Field::Metrics, Kind::Lines) => "metrics",
            (Field::Metrics, _) => "metric",
            (Field::Against, Kind::Heatmap) => "across",
            (Field::Against, _) => "against",
            (Field::By, Kind::Heatmap) => "down",
            (Field::By, _) => "by",
            (Field::Value, _) => "value",
            (Field::Scale, _) => "scale",
            (Field::Title, _) => "title",
        }
    }

    fn set_kind(&mut self, kind: Kind) {
        if kind == self.kind {
            return;
        }
        let was = self.against.chosen.first().cloned();
        let by = self.by.chosen.first().cloned();
        self.kind = kind;
        let chosen = self.metrics.chosen.clone();
        self.metrics = Picker::new(self.metrics.items.clone(), chosen, kind == Kind::Lines);
        self.against = self.against_for(kind, was.as_deref());
        self.by = self.by_for(kind, by.as_deref());
        // The rows of a heatmap are of another setting than its columns.
        let taken = self.rows_taken();
        if kind == Kind::Heatmap
            && self.by.chosen == taken
            && let Some(at) = self
                .by
                .items
                .iter()
                .position(|(_, key)| Some(key) != taken.first())
        {
            self.by.cursor = at;
            self.by.follow();
        }
    }

    /// The setting the columns of a heatmap are of, as the rows would name
    /// it.
    fn rows_taken(&self) -> Vec<String> {
        self.against
            .chosen
            .first()
            .and_then(|value| value.strip_prefix("config:"))
            .map(str::to_owned)
            .into_iter()
            .collect()
    }

    fn step_field(&mut self, forward: bool) {
        let fields = self.fields();
        let at = fields.iter().position(|f| *f == self.field).unwrap_or(0);
        let next = if forward {
            (at + 1) % fields.len()
        } else {
            (at + fields.len() - 1) % fields.len()
        };
        self.field = fields[next];
    }

    /// The chart as the form has it now, whether or not it could be kept.
    pub(crate) fn draft(&self) -> Custom {
        Custom {
            kind: self.kind,
            metrics: self.metrics.chosen.clone(),
            against: self.against.chosen.first().cloned().unwrap_or_else(step),
            by: self.by.chosen.first().cloned().unwrap_or_default(),
            value: self.value,
            log: self.log,
            title: self.title.trim().to_owned(),
        }
    }

    /// What is missing before the chart can be kept.
    fn missing(&self) -> Option<String> {
        if self.names.is_empty() {
            return Some("no run here has logged a metric yet".to_owned());
        }
        if self.metrics.chosen.is_empty() {
            return Some("choose a metric: move to one and press space".to_owned());
        }
        if self.kind == Kind::Points && self.against.chosen.is_empty() {
            return Some("choose what the points are drawn against".to_owned());
        }
        if self.kind == Kind::Heatmap {
            if self.settings.len() < 2 {
                return Some("these runs have fewer than two settings".to_owned());
            }
            if self.against.chosen.is_empty() || self.by.chosen.is_empty() {
                return Some("choose a setting across and a setting down".to_owned());
            }
            if self.by.chosen == self.rows_taken() {
                return Some("across and down: two different settings".to_owned());
            }
        }
        None
    }

    /// Take a key.
    pub(crate) fn key(&mut self, key: KeyEvent) -> Outcome {
        self.problem = None;
        let cycle = |all_len: usize, at: usize, forward: bool| {
            if forward {
                (at + 1) % all_len
            } else {
                (at + all_len - 1) % all_len
            }
        };
        match key.code {
            KeyCode::Esc => {
                // Out of a filter first, then out of the form.
                let picker = match self.field {
                    Field::Metrics => Some(&mut self.metrics),
                    Field::Against => Some(&mut self.against),
                    Field::By => Some(&mut self.by),
                    _ => None,
                };
                match picker {
                    Some(picker) if !picker.filter.is_empty() => {
                        picker.filter.clear();
                        picker.cursor = 0;
                        picker.follow();
                    }
                    _ => return Outcome::Cancelled,
                }
            }
            KeyCode::Enter => match self.missing() {
                Some(problem) => {
                    self.problem = Some(problem);
                    self.field = if self.metrics.chosen.is_empty() {
                        Field::Metrics
                    } else if self.kind == Kind::Heatmap && !self.against.chosen.is_empty() {
                        Field::By
                    } else {
                        Field::Against
                    };
                }
                None => return Outcome::Made(self.draft()),
            },
            KeyCode::Tab => self.step_field(true),
            KeyCode::BackTab => self.step_field(false),
            code => match self.field {
                Field::Kind => match code {
                    KeyCode::Left | KeyCode::Right => {
                        let at = Kind::ALL.iter().position(|k| *k == self.kind).unwrap_or(0);
                        self.set_kind(
                            Kind::ALL[cycle(Kind::ALL.len(), at, code == KeyCode::Right)],
                        );
                    }
                    KeyCode::Up => self.step_field(false),
                    KeyCode::Down => self.step_field(true),
                    _ => {}
                },
                Field::Metrics | Field::Against | Field::By => {
                    let picker = match self.field {
                        Field::Metrics => &mut self.metrics,
                        Field::Against => &mut self.against,
                        _ => &mut self.by,
                    };
                    // A key with control held is not something typed.
                    let typed = !key.modifiers.contains(KeyModifiers::CONTROL);
                    if !(typed && picker.key(code)) {
                        match code {
                            KeyCode::Up => self.step_field(false),
                            KeyCode::Down => self.step_field(true),
                            _ => {}
                        }
                    }
                }
                Field::Value => match code {
                    KeyCode::Left | KeyCode::Right => {
                        let at = Of::ALL.iter().position(|v| *v == self.value).unwrap_or(0);
                        self.value = Of::ALL[cycle(Of::ALL.len(), at, code == KeyCode::Right)];
                    }
                    KeyCode::Up => self.step_field(false),
                    KeyCode::Down => self.step_field(true),
                    _ => {}
                },
                Field::Scale => match code {
                    KeyCode::Left | KeyCode::Right | KeyCode::Char(' ') => self.log = !self.log,
                    KeyCode::Up => self.step_field(false),
                    KeyCode::Down => self.step_field(true),
                    _ => {}
                },
                Field::Title => match code {
                    KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                        self.title.push(c);
                    }
                    KeyCode::Backspace => {
                        self.title.pop();
                    }
                    KeyCode::Up => self.step_field(false),
                    KeyCode::Down => self.step_field(true),
                    _ => {}
                },
            },
        }
        Outcome::Open
    }
}
