//! Linux evdev tablet input.
//!
//! Coordinates are normalized over the device's calibrated absolute range;
//! the caller can map them to its single-monitor desktop/canvas bounds.

use evdev::{Device, EventSummary, InputEvent};
use std::{
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, TryRecvError},
    },
    thread,
    time::{Duration, UNIX_EPOCH},
};

#[cfg(test)]
const EV_KEY: u16 = 0x01;
#[cfg(test)]
const EV_ABS: u16 = 0x03;
const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
const ABS_PRESSURE: u16 = 0x18;
const ABS_TILT_X: u16 = 0x1a;
const ABS_TILT_Y: u16 = 0x1b;
const BTN_TOOL_PEN: u16 = 0x140;
const BTN_TOOL_RUBBER: u16 = 0x141;
const BTN_TOUCH: u16 = 0x14a;

/// A stylus/touch sample. `x` and `y` are in the inclusive normalized range 0..=1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenEvent {
    pub x: f32,
    pub y: f32,
    pub pressure: f32,
    pub tilt_x: f32,
    pub tilt_y: f32,
    pub time_ms: f64,
    pub down: bool,
    pub in_range: bool,
    pub eraser: bool,
}

/// Receiving handle returned by [`start`].
///
/// Dropping this handle stops and joins its polling thread, including while idle.
/// The internal unbounded queue preserves all samples, including pen-up.
pub struct Stream {
    pub aspect: f32,
    pub pressure: bool,
    pub tilt: bool,
    receiver: Receiver<PenEvent>,
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Stream {
    /// Receive the next event without blocking.
    pub fn try_recv(&self) -> Result<PenEvent, TryRecvError> {
        self.receiver.try_recv()
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AxisRange {
    min: i32,
    max: i32,
}

impl AxisRange {
    fn normalize(self, value: i32) -> f32 {
        let span = self.max.saturating_sub(self.min);
        if span <= 0 {
            return 0.0;
        }
        ((value.saturating_sub(self.min) as f32) / span as f32).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Default)]
struct State {
    x: i32,
    y: i32,
    pressure: i32,
    tilt_x: i32,
    tilt_y: i32,
    down: bool,
    touch_supported: bool,
    pen_in_range: bool,
    eraser: bool,
}

/// Return discovered tablet-like evdev devices as `(path, display_name)`.
pub fn devices() -> Vec<(String, String)> {
    let Ok(entries) = fs::read_dir("/dev/input") else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !is_event_node(&path) {
            continue;
        }
        let Ok(device) = Device::open(&path) else {
            continue;
        };
        if is_pen_device(&device) {
            found.push((
                path.to_string_lossy().into_owned(),
                device.name().unwrap_or("Unknown tablet").to_owned(),
            ));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// Start reading an evdev tablet in a background thread.
///
/// Dropping the returned stream stops and joins its background polling thread.
pub fn start(path: &str) -> Result<Stream, String> {
    let device = Device::open(path).map_err(|e| format!("open {path}: {e}"))?;
    if !is_pen_device(&device) {
        return Err(format!("{path} is not a pen tablet with absolute X/Y axes"));
    }
    let x_range = axis_range(&device, ABS_X)
        .ok_or_else(|| format!("{path} has no usable absolute X range"))?;
    let y_range = axis_range(&device, ABS_Y)
        .ok_or_else(|| format!("{path} has no usable absolute Y range"))?;
    let pressure_range = axis_range(&device, ABS_PRESSURE);
    let tilt = axis_range(&device, ABS_TILT_X).is_some();
    let aspect = (x_range.max - x_range.min) as f32 / (y_range.max - y_range.min) as f32;
    let touch_supported = device
        .supported_keys()
        .is_some_and(|keys| keys.contains(evdev::KeyCode(BTN_TOUCH)));
    device
        .set_nonblocking(true)
        .map_err(|e| format!("set {path} nonblocking: {e}"))?;

    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop);
    let worker = thread::Builder::new()
        .name("hwclone-tablet".into())
        .spawn(move || {
            read_loop(
                device,
                tx,
                worker_stop,
                x_range,
                y_range,
                pressure_range,
                touch_supported,
            )
        })
        .map_err(|e| format!("start tablet reader: {e}"))?;
    Ok(Stream {
        aspect,
        pressure: pressure_range.is_some(),
        tilt,
        receiver: rx,
        stop,
        worker: Some(worker),
    })
}

fn is_event_node(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("event"))
}

fn has_tablet_axes(device: &Device) -> bool {
    device.supported_absolute_axes().is_some_and(|axes| {
        axes.contains(evdev::AbsoluteAxisCode::ABS_X)
            && axes.contains(evdev::AbsoluteAxisCode::ABS_Y)
    })
}

fn is_pen_device(device: &Device) -> bool {
    has_tablet_axes(device)
        && device.supported_keys().is_some_and(|keys| {
            keys.contains(evdev::KeyCode(BTN_TOOL_PEN))
                || keys.contains(evdev::KeyCode(BTN_TOOL_RUBBER))
        })
}

fn axis_range(device: &Device, code: u16) -> Option<AxisRange> {
    device.get_absinfo().ok()?.find_map(|(axis, info)| {
        (axis.0 == code && info.maximum() > info.minimum()).then_some(AxisRange {
            min: info.minimum(),
            max: info.maximum(),
        })
    })
}

fn read_loop(
    mut device: Device,
    tx: mpsc::Sender<PenEvent>,
    stop: Arc<AtomicBool>,
    x_range: AxisRange,
    y_range: AxisRange,
    pressure_range: Option<AxisRange>,
    touch_supported: bool,
) {
    let mut state = State {
        touch_supported,
        ..State::default()
    };
    loop {
        if stop.load(Ordering::Acquire) {
            break;
        }
        match device.fetch_events() {
            Ok(events) => {
                for event in events {
                    if let Some(sample) =
                        update(event, &mut state, x_range, y_range, pressure_range)
                        && tx.send(sample).is_err()
                    {
                        return;
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(4));
            }
            Err(_) => break,
        }
    }
}

fn update(
    event: InputEvent,
    state: &mut State,
    x_range: AxisRange,
    y_range: AxisRange,
    pressure_range: Option<AxisRange>,
) -> Option<PenEvent> {
    let timestamp = event.timestamp();
    let report =
        matches!(event.destructure(), EventSummary::Synchronization(_, code, _) if code.0 == 0);
    match event.destructure() {
        EventSummary::AbsoluteAxis(_, axis, value) => match axis.0 {
            ABS_X => state.x = value,
            ABS_Y => state.y = value,
            ABS_PRESSURE => state.pressure = value,
            ABS_TILT_X => state.tilt_x = value,
            ABS_TILT_Y => state.tilt_y = value,
            _ => return None,
        },
        EventSummary::Key(_, key, raw_value) => {
            let value = raw_value != 0;
            match key.0 {
                BTN_TOOL_PEN => {
                    state.pen_in_range = value;
                    if !value {
                        state.down = false;
                        state.pressure = 0;
                    }
                }
                BTN_TOOL_RUBBER => {
                    state.eraser = value;
                    state.pen_in_range = value;
                    if !value {
                        state.down = false;
                        state.pressure = 0;
                    }
                }
                BTN_TOUCH => state.down = value,
                _ => return None,
            }
        }
        _ if report => {}
        _ => return None,
    }

    // One kernel frame can contain X, Y, pressure and several buttons. Never
    // invent a horizontal segment between the X and Y updates of a diagonal.
    if !report {
        return None;
    }
    // Pen proximity makes hovering useful to the UI; touch controls drawing.
    // Some tablets omit BTN_TOUCH and report pressure only.
    let pressure = pressure_range
        .map(|range| range.normalize(state.pressure))
        .unwrap_or_else(|| if state.down { 1.0 } else { 0.0 });
    let down = if state.touch_supported {
        state.down
    } else {
        pressure > 0.0
    };
    Some(PenEvent {
        x: x_range.normalize(state.x),
        y: y_range.normalize(state.y),
        pressure,
        tilt_x: state.tilt_x as f32,
        tilt_y: state.tilt_y as f32,
        time_ms: timestamp
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
            * 1000.0,
        down,
        in_range: state.pen_in_range || down,
        eraser: state.eraser,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(kind: u16, code: u16, value: i32) -> InputEvent {
        InputEvent::new(kind, code, value)
    }

    fn report(state: &mut State) -> PenEvent {
        let (x, y, p) = ranges();
        update(event(0, 0, 0), state, x, y, Some(p)).unwrap()
    }

    fn ranges() -> (AxisRange, AxisRange, AxisRange) {
        (
            AxisRange {
                min: 100,
                max: 1100,
            },
            AxisRange {
                min: 200,
                max: 2200,
            },
            AxisRange { min: 0, max: 2048 },
        )
    }

    #[test]
    fn maps_calibrated_absolute_coordinates() {
        let (x, y, _) = ranges();
        assert_eq!(x.normalize(600), 0.5);
        assert_eq!(y.normalize(1200), 0.5);
        assert_eq!(x.normalize(-50), 0.0);
        assert_eq!(y.normalize(3000), 1.0);
    }

    #[test]
    fn emits_pen_pressure_tilt_and_eraser_state() {
        let (xr, yr, pr) = ranges();
        let mut state = State {
            touch_supported: true,
            ..State::default()
        };
        update(event(EV_KEY, BTN_TOOL_PEN, 1), &mut state, xr, yr, Some(pr));
        update(event(EV_ABS, ABS_X, 600), &mut state, xr, yr, Some(pr));
        update(event(EV_ABS, ABS_Y, 1200), &mut state, xr, yr, Some(pr));
        update(
            event(EV_ABS, ABS_PRESSURE, 1024),
            &mut state,
            xr,
            yr,
            Some(pr),
        );
        update(event(EV_ABS, ABS_TILT_X, -12), &mut state, xr, yr, Some(pr));
        assert!(update(event(EV_KEY, BTN_TOUCH, 1), &mut state, xr, yr, Some(pr)).is_none());
        let sample = report(&mut state);
        assert_eq!((sample.x, sample.y), (0.5, 0.5));
        assert_eq!(sample.pressure, 0.5);
        assert_eq!(sample.tilt_x, -12.0);
        assert!(sample.down);
        assert!(!sample.eraser);
        update(event(EV_KEY, BTN_TOUCH, 0), &mut state, xr, yr, Some(pr));
        let release = report(&mut state);
        assert!(!release.down);

        update(
            event(EV_KEY, BTN_TOOL_RUBBER, 1),
            &mut state,
            xr,
            yr,
            Some(pr),
        );
        let rubber = report(&mut state);
        assert!(rubber.eraser);
    }

    #[test]
    fn pressure_only_down_is_supported() {
        let (xr, yr, pr) = ranges();
        let mut state = State::default();
        update(event(EV_KEY, BTN_TOOL_PEN, 1), &mut state, xr, yr, Some(pr));
        update(
            event(EV_ABS, ABS_PRESSURE, 400),
            &mut state,
            xr,
            yr,
            Some(pr),
        );
        let sample = report(&mut state);
        assert!(sample.down);
        assert!((sample.pressure - 400.0 / 2048.0).abs() < f32::EPSILON);
    }

    #[test]
    fn event_time_is_finite() {
        let (xr, yr, _) = ranges();
        let mut state = State::default();
        update(event(EV_KEY, BTN_TOOL_PEN, 1), &mut state, xr, yr, None);
        let sample = report(&mut state);
        assert!(sample.time_ms.is_finite());
    }
}
