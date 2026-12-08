//! What the dashboard knows and how keys change it. Nothing here draws.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use ounce::{
    ArtifactRecord, EventRecord, Mirror, OutputRecord, RunInfo, Scalars, Status, Store, Tail,
    TensorRecord, parse_jsonl,
};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::custom::{Board, Builder, Custom, Outcome};
use crate::cli::RunFilter;
use crate::commands::filter_runs;
use crate::commands::plot::{XKind, resolve_x};
use crate::glyphs::Look;
use crate::series;

/// Smoothing weights that `s` cycles through.
pub(crate) const SMOOTHING: [f64; 5] = [0.0, 0.6, 0.9, 0.97, 0.99];

/// Runs whose data stays in memory although they are not on screen, so that
/// moving back to them is instant.
const KEEP_LOADED: usize = 6;

/// How many runs `A` pins at most: each is read whole and drawn on every
/// chart.
const PIN_AT_ONCE: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tab {
    Charts,
    Overview,
    Events,
    Output,
    System,
    Weights,
    Artifacts,
}

impl Tab {
    pub(crate) const ALL: [Self; 7] = [
        Self::Charts,
        Self::Overview,
        Self::Events,
        Self::Output,
        Self::System,
        Self::Weights,
        Self::Artifacts,
    ];

    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::Charts => "Charts",
            Self::Overview => "Overview",
            Self::Events => "Events",
            Self::Output => "Output",
            Self::System => "System",
            Self::Weights => "Weights",
            Self::Artifacts => "Artifacts",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|t| *t == self).unwrap_or(0)
    }

    fn has_charts(self) -> bool {
        matches!(self, Self::Charts | Self::System)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Focus {
    Runs,
    Main,
}

/// Which filter the keyboard is typing into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Input {
    Runs,
    Metrics,
    /// What the horizontal axis of the charts should be.
    XAxis,
}

/// One chart of the Charts and System views.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Panel {
    /// One the user put together: its place among their charts.
    Mine(usize),
    /// The one drawn for every metric, by the metric's name.
    Metric(String),
}

/// Everything recorded by one run, kept up to date by reading only what was
/// appended since the last look.
pub(crate) struct RunData {
    pub scalars: Scalars,
    pub system: Scalars,
    pub events: Vec<EventRecord>,
    pub tensors: Vec<TensorRecord>,
    pub artifacts: Vec<ArtifactRecord>,
    pub output: Vec<OutputRecord>,
    tails: [Tail; 6],
}

impl RunData {
    fn new(run: &RunInfo) -> Self {
        Self {
            scalars: Scalars::default(),
            system: Scalars::default(),
            events: Vec::new(),
            tensors: Vec::new(),
            artifacts: Vec::new(),
            output: Vec::new(),
            tails: [
                Tail::new(run.metrics_path()),
                Tail::new(run.system_path()),
                Tail::new(run.events_path()),
                Tail::new(run.tensors_path()),
                Tail::new(run.artifacts_path()),
                Tail::new(run.output_path()),
            ],
        }
    }

    /// Read what is new. Returns whether anything changed.
    fn refresh(&mut self) -> bool {
        let mut changed = false;
        for index in 0..self.tails.len() {
            // A file that cannot be read right now is tried again next time.
            let Ok(chunk) = self.tails[index].read() else {
                continue;
            };
            if chunk.reset {
                match index {
                    0 => self.scalars = Scalars::default(),
                    1 => self.system = Scalars::default(),
                    2 => self.events.clear(),
                    3 => self.tensors.clear(),
                    4 => self.artifacts.clear(),
                    _ => self.output.clear(),
                }
                changed = true;
            }
            if chunk.bytes.is_empty() {
                continue;
            }
            changed = true;
            match index {
                0 => self.scalars.extend_from_jsonl(&chunk.bytes),
                1 => self.system.extend_from_jsonl(&chunk.bytes),
                2 => self.events.extend(parse_jsonl::<EventRecord>(&chunk.bytes)),
                3 => self
                    .tensors
                    .extend(parse_jsonl::<TensorRecord>(&chunk.bytes)),
                4 => self
                    .artifacts
                    .extend(parse_jsonl::<ArtifactRecord>(&chunk.bytes)),
                _ => self
                    .output
                    .extend(parse_jsonl::<OutputRecord>(&chunk.bytes)),
            }
        }
        changed
    }
}

/// How the chart area was last laid out; navigation needs to know.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Grid {
    pub cols: usize,
    pub rows: usize,
}

impl Grid {
    pub(crate) fn per_page(self) -> usize {
        (self.cols * self.rows).max(1)
    }
}

pub(crate) struct App {
    store: Store,
    filter: RunFilter,
    /// Every run the command-line filters let through, newest first.
    all: Vec<RunInfo>,
    /// Indices into `all` that pass the typed run filter.
    visible: Vec<usize>,
    pub cursor: usize,
    /// Ids of runs pinned for comparison, in the order they were pinned.
    pub pinned: Vec<String>,
    data: HashMap<String, RunData>,
    /// Ids in `data`, most recently used last.
    recent: Vec<String>,
    pub tab: Tab,
    pub focus: Focus,
    pub smooth: usize,
    /// What everything is drawn with; `d` moves to the next style.
    pub look: Look,
    pub log_y: bool,
    /// What the charts are drawn against.
    pub x: XKind,
    /// The text being typed for a new horizontal axis.
    pub x_input: String,
    /// A place on the horizontal axis whose values are read off, in the
    /// zoomed chart.
    pub pointer: Option<f64>,
    /// The stretch of the horizontal axis shown, when not all of it.
    pub window: Option<(f64, f64)>,
    /// Set by the view: the horizontal extent of the zoomed chart's data,
    /// and how many columns it is drawn on.
    pub span: Option<(f64, f64)>,
    pub plot_cols: u16,
    /// Something to tell the user once, such as why a key did nothing.
    pub notice: Option<String>,
    pub metric_filter: String,
    pub run_filter: String,
    pub input: Option<Input>,
    /// The charts the user put together, kept with the store.
    pub board: Board,
    /// The form a chart is being put together in, while it is open.
    pub builder: Option<Builder>,
    /// A chart of the user's that was just removed, and where it was.
    removed: Option<(usize, Custom)>,
    /// Selected chart, as an index into [`App::panels`].
    pub panel: usize,
    pub zoom: bool,
    /// Lines scrolled down in the text tabs.
    pub scroll: usize,
    /// Events tab: stay at the newest event.
    pub follow: bool,
    /// Selected row in the weights tab.
    pub tensor: usize,
    pub help: bool,
    pub quit: bool,
    /// Set by the view on every draw.
    pub grid: Grid,
    pub runs_page: usize,
    pub now: f64,
    /// Set when the store is a copy of one on another machine: where the
    /// original is and when the copy was last brought up to date.
    pub mirror: Option<Mirror>,
    /// Why the latest sync failed, if one is being kept up in the
    /// background and it did.
    pub sync_problem: Option<Arc<Mutex<Option<String>>>>,
}

impl App {
    pub(crate) fn new(store: Store, filter: RunFilter) -> Result<Self> {
        let board = Board::load(store.root());
        let mut app = Self {
            // Said once, and the dashboard opens all the same.
            notice: board.problem.clone(),
            board,
            builder: None,
            removed: None,
            store,
            filter,
            all: Vec::new(),
            visible: Vec::new(),
            cursor: 0,
            pinned: Vec::new(),
            data: HashMap::new(),
            recent: Vec::new(),
            tab: Tab::Charts,
            focus: Focus::Runs,
            smooth: 0,
            look: Look::default(),
            log_y: false,
            x: XKind::Step,
            x_input: String::new(),
            pointer: None,
            window: None,
            span: None,
            plot_cols: 80,
            metric_filter: String::new(),
            run_filter: String::new(),
            input: None,
            panel: 0,
            zoom: false,
            scroll: 0,
            follow: true,
            tensor: 0,
            help: false,
            quit: false,
            grid: Grid { cols: 1, rows: 1 },
            runs_page: 10,
            now: ounce::now(),
            mirror: None,
            sync_problem: None,
        };
        app.refresh_runs()?;
        app.refresh_data();
        Ok(app)
    }

    pub(crate) fn store(&self) -> &Store {
        &self.store
    }

    // -- runs ---------------------------------------------------------------

    /// Re-read the list of runs, keeping the cursor on the run it was on.
    /// A cursor resting on the newest run stays on the newest run, so a
    /// dashboard left open follows new runs as they start.
    pub(crate) fn refresh_runs(&mut self) -> Result<()> {
        self.now = ounce::now();
        let held = (self.cursor > 0)
            .then(|| self.current().map(|r| r.meta.id.clone()))
            .flatten();
        self.mirror = self.store.mirror();
        self.all = filter_runs(self.store.runs()?, &self.filter, self.now)?;
        self.apply_run_filter(held);
        self.pinned
            .retain(|id| self.all.iter().any(|r| &r.meta.id == id));
        Ok(())
    }

    fn apply_run_filter(&mut self, hold: Option<String>) {
        let needle = self.run_filter.to_lowercase();
        let now = self.now;
        self.visible = (0..self.all.len())
            .filter(|&i| {
                let run = &self.all[i];
                needle.is_empty()
                    || [
                        run.meta.name.as_str(),
                        run.meta.id.as_str(),
                        run.meta.project.as_str(),
                        run.status_at(now).as_str(),
                    ]
                    .iter()
                    .any(|field| field.to_lowercase().contains(&needle))
                    || run
                        .meta
                        .tags
                        .iter()
                        .any(|t| t.to_lowercase().contains(&needle))
            })
            .collect();
        self.cursor = hold
            .and_then(|id| self.visible.iter().position(|&i| self.all[i].meta.id == id))
            .unwrap_or_else(|| self.cursor.min(self.visible.len().saturating_sub(1)));
    }

    /// The runs listed in the left pane.
    pub(crate) fn runs(&self) -> impl ExactSizeIterator<Item = &RunInfo> {
        self.visible.iter().map(|&i| &self.all[i])
    }

    pub(crate) fn total_runs(&self) -> usize {
        self.all.len()
    }

    /// The run under the cursor.
    pub(crate) fn current(&self) -> Option<&RunInfo> {
        self.visible.get(self.cursor).map(|&i| &self.all[i])
    }

    /// The runs drawn on the charts, each with the index of its colour: the
    /// pinned runs, then the run under the cursor if it is not pinned.
    pub(crate) fn shown(&self) -> Vec<(usize, &RunInfo)> {
        let mut shown: Vec<(usize, &RunInfo)> = self
            .pinned
            .iter()
            .filter_map(|id| self.all.iter().find(|r| &r.meta.id == id))
            .enumerate()
            .collect();
        if let Some(current) = self.current()
            && !self.pinned.contains(&current.meta.id)
        {
            shown.push((shown.len(), current));
        }
        shown
    }

    /// The colour index of a run, if it is on the charts.
    pub(crate) fn color_of(&self, id: &str) -> Option<usize> {
        self.shown()
            .into_iter()
            .find(|(_, r)| r.meta.id == id)
            .map(|(i, _)| i)
    }

    pub(crate) fn data(&self, id: &str) -> Option<&RunData> {
        self.data.get(id)
    }

    /// Load or update the data of every run on screen. Returns whether
    /// anything changed.
    pub(crate) fn refresh_data(&mut self) -> bool {
        self.now = ounce::now();
        let wanted: Vec<(String, RunInfo)> = self
            .shown()
            .into_iter()
            .map(|(_, r)| (r.meta.id.clone(), r.clone()))
            .collect();
        let mut changed = false;
        for (id, run) in &wanted {
            let data = self
                .data
                .entry(id.clone())
                .or_insert_with(|| RunData::new(run));
            changed |= data.refresh();
            self.recent.retain(|r| r != id);
            self.recent.push(id.clone());
        }
        // Forget the least recently viewed runs beyond a small reserve.
        while self.recent.len() > wanted.len() + KEEP_LOADED {
            let dropped = self.recent.remove(0);
            self.data.remove(&dropped);
        }
        changed
    }

    // -- what the main pane shows ---------------------------------------------

    /// Names of the series the chart tabs show, after the typed filter.
    pub(crate) fn metric_names(&self) -> Vec<String> {
        let system = self.tab == Tab::System;
        let mut names: Vec<&str> = self
            .shown()
            .iter()
            .filter_map(|(_, run)| self.data.get(&run.meta.id))
            .flat_map(|data| {
                if system {
                    data.system.names()
                } else {
                    data.scalars.names()
                }
            })
            .collect();
        names.sort_unstable();
        names.dedup();
        let patterns: Vec<String> = if self.metric_filter.is_empty() {
            Vec::new()
        } else {
            vec![self.metric_filter.clone()]
        };
        // While typing, a word finds everything containing it, even when it
        // also happens to be a metric's exact name.
        names
            .iter()
            .filter(|name| {
                patterns.is_empty()
                    || if self.metric_filter.contains(['*', '?']) {
                        series::glob(&self.metric_filter, name)
                    } else {
                        name.to_lowercase()
                            .contains(&self.metric_filter.to_lowercase())
                    }
            })
            .map(ToString::to_string)
            .collect()
    }

    /// Every metric that any listed run has logged.
    fn all_metrics(&self) -> Vec<String> {
        let mut metrics: Vec<String> = self
            .runs()
            .flat_map(|run| run.summary.metrics.keys().cloned())
            .collect();
        metrics.sort();
        metrics.dedup();
        metrics
    }

    /// The charts of the chart views, in the order they are laid out: the
    /// user's own first, then one for every metric.
    pub(crate) fn panels(&self) -> Vec<Panel> {
        let mut panels: Vec<Panel> = Vec::new();
        if self.tab == Tab::Charts {
            panels.extend(
                self.board
                    .charts
                    .iter()
                    .enumerate()
                    .filter(|(_, chart)| {
                        self.metric_filter.is_empty() || chart.matches(&self.metric_filter)
                    })
                    .map(|(at, _)| Panel::Mine(at)),
            );
        }
        panels.extend(self.metric_names().into_iter().map(Panel::Metric));
        panels
    }

    /// The place among the user's charts of the selected one, when the
    /// selected chart is one of theirs.
    pub(crate) fn selected_mine(&self) -> Option<usize> {
        if self.focus != Focus::Main || self.tab != Tab::Charts {
            return None;
        }
        match self.panels().get(self.panel) {
            Some(Panel::Mine(at)) => Some(*at),
            _ => None,
        }
    }

    /// What a chart is drawn against.
    fn x_of(&self, panel: Option<&Panel>) -> XKind {
        match panel {
            Some(Panel::Mine(at)) => self.board.charts.get(*at).map_or(XKind::Step, Custom::x),
            _ if self.tab == Tab::System => XKind::Time,
            _ => self.x.clone(),
        }
    }

    /// What the selected chart is drawn against.
    pub(crate) fn selected_x(&self) -> XKind {
        self.x_of(self.panels().get(self.panel))
    }

    // -- charts of the user's own ---------------------------------------------

    /// Keep the charts, and say so if that did not work: they are still
    /// there until the dashboard closes.
    fn save_board(&mut self) {
        if let Err(e) = self.board.save() {
            self.notice = Some(format!("the charts could not be saved: {e}"));
        }
    }

    /// Open the form: for a new chart, or to change the one at `editing`.
    fn open_builder(&mut self, editing: Option<usize>) {
        // A new chart starts from the one the cursor is on.
        let suggest = match self.panels().get(self.panel) {
            Some(Panel::Metric(name)) if self.focus == Focus::Main => Some(name.clone()),
            _ => None,
        };
        let from = editing.and_then(|at| self.board.charts.get(at).map(|chart| (at, chart)));
        self.builder = Some(Builder::new(
            self.all_metrics(),
            self.config_keys(),
            from,
            suggest.as_deref(),
        ));
    }

    /// Put a chart the form made onto the board, and the cursor onto it.
    fn keep(&mut self, chart: Custom, editing: Option<usize>) {
        let at = match editing.filter(|at| *at < self.board.charts.len()) {
            Some(at) => {
                self.board.charts[at] = chart;
                at
            }
            None => {
                self.board.charts.push(chart);
                self.board.charts.len() - 1
            }
        };
        self.removed = None;
        self.save_board();
        // Somewhere it can be seen: a filter might hide it.
        self.metric_filter.clear();
        self.set_tab(Tab::Charts);
        self.focus = Focus::Main;
        self.zoom = false;
        self.pointer = None;
        self.window = None;
        self.panel = at;
    }

    fn remove_mine(&mut self, at: usize) {
        if at >= self.board.charts.len() {
            return;
        }
        let chart = self.board.charts.remove(at);
        self.notice = Some(format!("removed \"{}\": u puts it back", chart.name()));
        self.removed = Some((at, chart));
        self.zoom = false;
        self.pointer = None;
        self.window = None;
        self.save_board_quietly();
    }

    /// As [`App::save_board`], when there is already something to say.
    fn save_board_quietly(&mut self) {
        let said = self.notice.take();
        self.save_board();
        if self.notice.is_none() {
            self.notice = said;
        }
    }

    fn put_back(&mut self) {
        let Some((at, chart)) = self.removed.take() else {
            return;
        };
        let at = at.min(self.board.charts.len());
        self.board.charts.insert(at, chart);
        self.save_board();
        if self.metric_filter.is_empty() && self.tab == Tab::Charts {
            self.panel = at;
        }
    }

    /// Move the selected chart of the user's one place earlier or later.
    fn move_mine(&mut self, at: usize, later: bool) {
        if !self.metric_filter.is_empty() {
            self.notice = Some("clear the filter (esc) to move a chart".to_owned());
            return;
        }
        let to = if later { at + 1 } else { at.wrapping_sub(1) };
        if to >= self.board.charts.len() {
            return;
        }
        self.board.charts.swap(at, to);
        self.panel = to;
        self.save_board();
    }

    /// The latest record of every tensor of the current run, in the order
    /// the tensors were first logged, after the typed filter.
    pub(crate) fn tensor_rows(&self) -> Vec<&TensorRecord> {
        let Some(data) = self.current().and_then(|run| self.data.get(&run.meta.id)) else {
            return Vec::new();
        };
        let needle = self.metric_filter.to_lowercase();
        let mut rows: Vec<&TensorRecord> = Vec::new();
        for record in &data.tensors {
            if !needle.is_empty() && !record.name.to_lowercase().contains(&needle) {
                continue;
            }
            match rows
                .iter_mut()
                .find(|r| r.name == record.name && r.kind == record.kind)
            {
                Some(slot) if slot.s <= record.s => *slot = record,
                Some(_) => {}
                None => rows.push(record),
            }
        }
        rows
    }

    /// Every snapshot of one tensor, oldest first.
    pub(crate) fn tensor_history(&self, name: &str, kind: &str) -> Vec<&TensorRecord> {
        let Some(data) = self.current().and_then(|run| self.data.get(&run.meta.id)) else {
            return Vec::new();
        };
        let mut history: Vec<&TensorRecord> = data
            .tensors
            .iter()
            .filter(|t| t.name == name && t.kind == kind)
            .collect();
        history.sort_by_key(|t| t.s);
        history
    }

    pub(crate) fn smoothing(&self) -> f64 {
        SMOOTHING[self.smooth % SMOOTHING.len()]
    }

    // -- keys ---------------------------------------------------------------

    pub(crate) fn on_key(&mut self, key: KeyEvent) {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            self.quit = true;
            return;
        }
        if self.help {
            self.help = false;
            return;
        }
        self.notice = None;
        if let Some(builder) = &mut self.builder {
            match builder.key(key) {
                Outcome::Open => {}
                Outcome::Cancelled => self.builder = None,
                Outcome::Made(chart) => {
                    let editing = builder.editing;
                    self.builder = None;
                    self.keep(chart, editing);
                }
            }
            return;
        }
        if let Some(target) = self.input {
            self.type_key(target, key);
            return;
        }
        // Shifted arrows take the big steps that the capital letters do.
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let code = match (key.code, shift) {
            (KeyCode::Left, true) => KeyCode::Char('H'),
            (KeyCode::Right, true) => KeyCode::Char('L'),
            (code, _) => code,
        };
        match code {
            KeyCode::Char('q') => self.quit = true,
            KeyCode::Char('?') => self.help = true,
            KeyCode::Tab => self.set_tab(Tab::ALL[(self.tab.index() + 1) % Tab::ALL.len()]),
            KeyCode::BackTab => {
                self.set_tab(Tab::ALL[(self.tab.index() + Tab::ALL.len() - 1) % Tab::ALL.len()]);
            }
            KeyCode::Char(c @ '1'..='7') => self.set_tab(Tab::ALL[c as usize - '1' as usize]),
            KeyCode::Char('s') => self.smooth = (self.smooth + 1) % SMOOTHING.len(),
            // A chart of the user's has a scale of its own.
            KeyCode::Char('y') => match self.selected_mine() {
                Some(at) => {
                    self.board.charts[at].log = !self.board.charts[at].log;
                    self.save_board();
                }
                None => self.log_y = !self.log_y,
            },
            KeyCode::Char('a') if self.tab == Tab::Charts => self.open_builder(None),
            KeyCode::Char('u') if self.tab == Tab::Charts && self.removed.is_some() => {
                self.put_back();
            }
            KeyCode::Char('x') => {
                // Step and time, turn about; from anything else, back to step.
                let next = if self.x == XKind::Step {
                    XKind::Time
                } else {
                    XKind::Step
                };
                self.set_x(next);
            }
            KeyCode::Char('X') => {
                self.x_input.clear();
                self.input = Some(Input::XAxis);
            }
            KeyCode::Char('d') => self.look = self.look.next(),
            KeyCode::Char('c') => self.pinned.clear(),
            KeyCode::Char('A') => self.pin_listed(),
            KeyCode::Char('/') => {
                self.input = Some(match (self.focus, self.tab) {
                    (Focus::Main, Tab::Charts | Tab::System | Tab::Weights) => Input::Metrics,
                    _ => Input::Runs,
                });
            }
            KeyCode::Esc => self.escape(),
            code => match self.focus {
                Focus::Runs => self.runs_key(code),
                Focus::Main => self.main_key(code),
            },
        }
    }

    /// Pin every listed run, for the charts that take the runs together.
    /// Up to a number that a screen and a memory can hold: past it, the
    /// list has to be narrowed first.
    fn pin_listed(&mut self) {
        let ids: Vec<String> = self.runs().map(|run| run.meta.id.clone()).collect();
        for id in ids.iter().take(PIN_AT_ONCE) {
            if !self.pinned.contains(id) {
                self.pinned.push(id.clone());
            }
        }
        if ids.len() > PIN_AT_ONCE {
            self.notice = Some(format!(
                "pinned the first {PIN_AT_ONCE} of {} listed runs: / narrows the list",
                ids.len()
            ));
        }
    }

    /// Draw the charts against something else. Places along the old axis
    /// mean nothing on the new one.
    fn set_x(&mut self, x: XKind) {
        if self.x != x {
            self.x = x;
            self.pointer = None;
            self.window = None;
        }
    }

    /// Every config key any listed run has, by dotted name.
    fn config_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .runs()
            .flat_map(|run| ounce::flatten(&run.meta.config).into_iter().map(|(k, _)| k))
            .collect();
        keys.sort();
        keys.dedup();
        keys
    }

    /// Take what was typed as the new horizontal axis, or say why not.
    fn apply_x_input(&mut self) {
        let mut metrics: Vec<String> = self
            .runs()
            .flat_map(|run| run.summary.metrics.keys().cloned())
            .collect();
        metrics.sort();
        metrics.dedup();
        let names: Vec<&str> = metrics.iter().map(String::as_str).collect();
        match resolve_x(&self.x_input, &names, &self.config_keys()) {
            Ok(x) => self.set_x(x),
            Err(problem) => self.notice = Some(problem.to_string()),
        }
    }

    fn type_key(&mut self, target: Input, key: KeyEvent) {
        let text = match target {
            Input::Runs => &mut self.run_filter,
            Input::Metrics => &mut self.metric_filter,
            Input::XAxis => &mut self.x_input,
        };
        match key.code {
            KeyCode::Enter => {
                self.input = None;
                if target == Input::XAxis {
                    self.apply_x_input();
                }
            }
            KeyCode::Esc => {
                text.clear();
                self.input = None;
            }
            KeyCode::Backspace => {
                text.pop();
            }
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => text.push(c),
            _ => return,
        }
        match target {
            Input::Runs => {
                let held = self.current().map(|r| r.meta.id.clone());
                self.apply_run_filter(held);
                self.reset_run_view();
            }
            Input::Metrics => {
                self.panel = 0;
                self.tensor = 0;
            }
            Input::XAxis => {}
        }
    }

    /// Step back out of whatever is innermost.
    fn escape(&mut self) {
        if self.zoom && self.pointer.is_some() {
            self.pointer = None;
        } else if self.zoom && self.window.is_some() {
            self.window = None;
        } else if self.zoom {
            self.zoom = false;
        } else if self.focus == Focus::Main && !self.metric_filter.is_empty() {
            self.metric_filter.clear();
            self.panel = 0;
            self.tensor = 0;
        } else if self.focus == Focus::Main {
            self.focus = Focus::Runs;
        } else if !self.run_filter.is_empty() {
            self.run_filter.clear();
            let held = self.current().map(|r| r.meta.id.clone());
            self.apply_run_filter(held);
        }
    }

    fn set_tab(&mut self, tab: Tab) {
        if tab != self.tab {
            // Chart tabs keep their own notion of which panel is selected.
            if tab.has_charts() || self.tab.has_charts() {
                self.panel = 0;
                self.zoom = false;
                // The two chart tabs do not share a horizontal axis.
                self.pointer = None;
                self.window = None;
            }
            self.tab = tab;
            self.scroll = 0;
            self.follow = true;
        }
    }

    /// Views that describe one run start over when the run changes.
    fn reset_run_view(&mut self) {
        self.scroll = 0;
        self.follow = true;
        self.tensor = 0;
    }

    fn move_cursor(&mut self, to: usize) {
        let to = to.min(self.visible.len().saturating_sub(1));
        if to != self.cursor {
            self.cursor = to;
            self.reset_run_view();
        }
    }

    fn runs_key(&mut self, code: KeyCode) {
        let page = self.runs_page.max(1);
        match code {
            KeyCode::Up | KeyCode::Char('k') => self.move_cursor(self.cursor.saturating_sub(1)),
            KeyCode::Down | KeyCode::Char('j') => self.move_cursor(self.cursor + 1),
            KeyCode::PageUp => self.move_cursor(self.cursor.saturating_sub(page)),
            KeyCode::PageDown => self.move_cursor(self.cursor + page),
            KeyCode::Home | KeyCode::Char('g') => self.move_cursor(0),
            KeyCode::End | KeyCode::Char('G') => self.move_cursor(usize::MAX),
            KeyCode::Char(' ') => {
                if let Some(id) = self.current().map(|r| r.meta.id.clone()) {
                    match self.pinned.iter().position(|p| *p == id) {
                        Some(at) => {
                            self.pinned.remove(at);
                        }
                        None => self.pinned.push(id),
                    }
                }
            }
            KeyCode::Right | KeyCode::Char('l') | KeyCode::Enter => self.focus = Focus::Main,
            _ => {}
        }
    }

    fn main_key(&mut self, code: KeyCode) {
        match self.tab {
            Tab::Charts | Tab::System => self.charts_key(code),
            Tab::Weights => {
                let rows = self.tensor_rows().len();
                match code {
                    KeyCode::Up | KeyCode::Char('k') => self.tensor = self.tensor.saturating_sub(1),
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.tensor = (self.tensor + 1).min(rows.saturating_sub(1));
                    }
                    KeyCode::Home | KeyCode::Char('g') => self.tensor = 0,
                    KeyCode::End | KeyCode::Char('G') => self.tensor = rows.saturating_sub(1),
                    KeyCode::Left | KeyCode::Char('h') => self.focus = Focus::Runs,
                    _ => {}
                }
            }
            Tab::Overview | Tab::Events | Tab::Output | Tab::Artifacts => match code {
                KeyCode::Up | KeyCode::Char('k') => {
                    self.follow = false;
                    self.scroll = self.scroll.saturating_sub(1);
                }
                KeyCode::Down | KeyCode::Char('j') => self.scroll += 1,
                KeyCode::PageUp => {
                    self.follow = false;
                    self.scroll = self.scroll.saturating_sub(10);
                }
                KeyCode::PageDown => self.scroll += 10,
                KeyCode::Home | KeyCode::Char('g') => {
                    self.follow = false;
                    self.scroll = 0;
                }
                KeyCode::End | KeyCode::Char('G') => {
                    self.follow = true;
                    self.scroll = usize::MAX / 2;
                }
                KeyCode::Left | KeyCode::Char('h') => self.focus = Focus::Runs,
                _ => {}
            },
        }
    }

    /// Move the cursor of the zoomed chart by so many columns. Past the
    /// edge of a stretch that was zoomed into, the stretch moves along.
    fn move_cursor_along(&mut self, columns: f64) {
        let Some((lo, hi)) = self.window.or(self.span) else {
            return;
        };
        let step = (hi - lo) / f64::from(self.plot_cols.max(2) - 1);
        let (whole_lo, whole_hi) = self.span.unwrap_or((lo, hi));
        let at = match self.pointer {
            Some(at) => at + columns * step,
            // Coming in from the right lands on the newest point, which is
            // the one most often wanted.
            None if columns < 0.0 => hi,
            None => lo,
        }
        .clamp(whole_lo.min(lo), whole_hi.max(hi));
        if let Some((from, to)) = self.window {
            let shift = if at < from {
                at - from
            } else if at > to {
                at - to
            } else {
                0.0
            };
            self.window = Some((from + shift, to + shift));
        }
        self.pointer = Some(at);
    }

    /// Show half as much of the horizontal axis, or twice as much, around
    /// the cursor (or the middle).
    fn zoom_along(&mut self, closer: bool) {
        let Some((whole_lo, whole_hi)) = self.span else {
            return;
        };
        let (lo, hi) = self.window.unwrap_or((whole_lo, whole_hi));
        let centre = self
            .pointer
            .unwrap_or_else(|| f64::midpoint(lo, hi))
            .clamp(lo, hi);
        let width = if closer {
            (hi - lo) / 2.0
        } else {
            (hi - lo) * 2.0
        };
        if !closer && width >= whole_hi - whole_lo {
            self.window = None;
            return;
        }
        // A thousandth of the run is as close as it gets.
        if closer && width < (whole_hi - whole_lo) / 1024.0 {
            return;
        }
        let mut from = centre - width / 2.0;
        let mut to = centre + width / 2.0;
        if from < whole_lo {
            (from, to) = (whole_lo, to + (whole_lo - from));
        }
        if to > whole_hi {
            (from, to) = (from - (to - whole_hi), whole_hi);
        }
        self.window = Some((from.max(whole_lo), to));
    }

    fn charts_key(&mut self, code: KeyCode) {
        let panels = self.panels();
        let count = panels.len();
        let last = count.saturating_sub(1);
        let mine = self.selected_mine();
        match (code, mine) {
            (KeyCode::Char('e'), Some(at)) => return self.open_builder(Some(at)),
            (KeyCode::Char('D'), Some(at)) => return self.remove_mine(at),
            (KeyCode::Char('<'), Some(at)) => return self.move_mine(at, false),
            (KeyCode::Char('>'), Some(at)) => return self.move_mine(at, true),
            (KeyCode::Char('e' | 'D' | '<' | '>'), None) if self.tab == Tab::Charts => {
                self.notice = Some(
                    "that chart is drawn for every metric: a adds one of your own, to change, \
                     move or remove"
                        .to_owned(),
                );
                return;
            }
            _ => {}
        }
        let was = (self.panel, self.x_of(panels.get(self.panel)));
        let cols = if self.zoom { 1 } else { self.grid.cols.max(1) };
        let per_page = if self.zoom { 1 } else { self.grid.per_page() };
        // In a zoomed chart, sideways is along the chart.
        if self.zoom {
            match code {
                KeyCode::Left | KeyCode::Char('h') => return self.move_cursor_along(-1.0),
                KeyCode::Right | KeyCode::Char('l') => return self.move_cursor_along(1.0),
                KeyCode::Char('H') => return self.move_cursor_along(-10.0),
                KeyCode::Char('L') => return self.move_cursor_along(10.0),
                KeyCode::Char('+' | '=') => return self.zoom_along(true),
                KeyCode::Char('-' | '_') => return self.zoom_along(false),
                KeyCode::Char('0') => {
                    self.window = None;
                    self.pointer = None;
                    return;
                }
                _ => {}
            }
        }
        match code {
            KeyCode::Left | KeyCode::Char('h') => {
                if self.panel.is_multiple_of(cols) {
                    self.focus = Focus::Runs;
                } else {
                    self.panel -= 1;
                }
            }
            KeyCode::Right | KeyCode::Char('l') => self.panel = (self.panel + 1).min(last),
            KeyCode::Up | KeyCode::Char('k') => {
                if self.panel >= cols {
                    self.panel -= cols;
                }
            }
            KeyCode::Down | KeyCode::Char('j') => {
                if self.panel + cols <= last {
                    self.panel += cols;
                } else if self.panel / cols < last / cols {
                    // The row below is shorter: land on its last chart.
                    self.panel = last;
                }
            }
            KeyCode::PageUp | KeyCode::Char('[') => {
                self.panel = self.panel.saturating_sub(per_page);
            }
            KeyCode::PageDown | KeyCode::Char(']') => {
                self.panel = (self.panel + per_page).min(last);
            }
            KeyCode::Home | KeyCode::Char('g') => self.panel = 0,
            KeyCode::End | KeyCode::Char('G') => self.panel = last,
            KeyCode::Enter | KeyCode::Char('z') => {
                self.zoom = !self.zoom && count > 0;
                // A cursor belongs to the zoomed chart it was put on.
                self.pointer = None;
            }
            _ => {}
        }
        // A place along one axis means nothing along another.
        if self.panel != was.0 && self.x_of(panels.get(self.panel)) != was.1 {
            self.pointer = None;
            self.window = None;
        }
    }

    /// Whether any run on screen could still change.
    pub(crate) fn anything_running(&self) -> bool {
        self.all
            .iter()
            .any(|r| r.status_at(self.now) == Status::Running)
    }
}
