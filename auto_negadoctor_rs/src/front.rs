//! Keep the debug-UI window in front of darktable (port of
//! `common/debug_ui_base.py`'s `keep_in_front` / `own_by_darktable`).
//!
//! darktable is a different process that activates itself on mere mouse-over
//! and keeps its GUI live while a Lua action waits on our UI, so a plain
//! launched window can end up covered by darktable (and the taskbar sees it
//! "open" with no visible window).  On Windows we make our window an OWNED
//! window of darktable's main window (an owned window is always kept above its
//! owner), force it to the foreground on start, re-assert the foreground for a
//! short grace period while the pointer is over our window, and re-activate it
//! whenever the pointer enters our window.

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStringExt;
    use std::path::Path;
    use std::time::Instant;

    #[repr(C)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetForegroundWindow() -> *mut c_void;
        fn GetWindowThreadProcessId(hwnd: *mut c_void, pid: *mut u32) -> u32;
        fn SetWindowPos(
            hwnd: *mut c_void,
            insert_after: *mut c_void,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
        fn BringWindowToTop(hwnd: *mut c_void) -> i32;
        fn SetForegroundWindow(hwnd: *mut c_void) -> i32;
        fn AttachThreadInput(id_attach: u32, id_attach_to: u32, attach: i32) -> i32;
        fn ShowWindow(hwnd: *mut c_void, cmd_show: i32) -> i32;
        fn IsIconic(hwnd: *mut c_void) -> i32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
        fn GetWindow(hwnd: *mut c_void, cmd: u32) -> *mut c_void;
        fn GetWindowRect(hwnd: *mut c_void, rect: *mut Rect) -> i32;
        fn EnumWindows(callback: unsafe extern "system" fn(*mut c_void, isize) -> i32, lparam: isize) -> i32;
        fn SetWindowLongPtrW(hwnd: *mut c_void, index: i32, value: *mut c_void) -> *mut c_void;
        fn GetWindowLongPtrW(hwnd: *mut c_void, index: i32) -> *mut c_void;
        fn GetCursorPos(point: *mut Point) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn QueryFullProcessImageNameW(
            process: *mut c_void,
            flags: u32,
            exe_name: *mut u16,
            size: *mut u32,
        ) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    fn is_foreground(hwnd: *mut c_void) -> bool {
        unsafe { GetForegroundWindow() == hwnd }
    }

    fn cursor_over_window(hwnd: *mut c_void) -> bool {
        unsafe {
            let mut r = Rect { left: 0, top: 0, right: 0, bottom: 0 };
            if GetWindowRect(hwnd, &mut r) == 0 {
                return false;
            }
            let mut p = Point { x: 0, y: 0 };
            if GetCursorPos(&mut p) == 0 {
                return false;
            }
            p.x >= r.left && p.x <= r.right && p.y >= r.top && p.y <= r.bottom
        }
    }

    pub fn bring_to_front(hwnd: *mut c_void) {
        if hwnd.is_null() {
            return;
        }
        unsafe {
            if IsIconic(hwnd) != 0 {
                ShowWindow(hwnd, 9); // SW_RESTORE
            }
            ShowWindow(hwnd, 5); // SW_SHOW
            if is_foreground(hwnd) {
                return;
            }
            let fg = GetForegroundWindow();
            let me = GetCurrentThreadId();
            let fg_tid = if fg.is_null() { 0 } else { GetWindowThreadProcessId(fg, std::ptr::null_mut()) };
            let attached = fg_tid != 0 && fg_tid != me && AttachThreadInput(me, fg_tid, 1) != 0;
            let flags = 0x0001u32 | 0x0002 | 0x0040; // NOSIZE | NOMOVE | SHOWWINDOW
            SetWindowPos(hwnd, -1isize as *mut c_void, 0, 0, 0, 0, flags); // HWND_TOPMOST
            SetWindowPos(hwnd, -2isize as *mut c_void, 0, 0, 0, 0, flags); // HWND_NOTOPMOST
            BringWindowToTop(hwnd);
            SetForegroundWindow(hwnd);
            if attached {
                AttachThreadInput(me, fg_tid, 0);
            }
        }
    }

    fn process_exe_of_hwnd(hwnd: *mut c_void) -> String {
        unsafe {
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(hwnd, &mut pid);
            if pid == 0 {
                return String::new();
            }
            let h = OpenProcess(0x1000, 0, pid); // QUERY_LIMITED_INFORMATION
            if h.is_null() {
                return String::new();
            }
            let mut buf = [0u16; 1024];
            let mut size = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(h, 0, buf.as_mut_ptr(), &mut size);
            CloseHandle(h);
            if ok == 0 {
                return String::new();
            }
            let s = std::ffi::OsString::from_wide(&buf[..size as usize])
                .to_string_lossy()
                .to_string();
            Path::new(&s)
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default()
        }
    }

    unsafe extern "system" fn enum_proc(hwnd: *mut c_void, lparam: isize) -> i32 {
        unsafe {
            let found = &mut *(lparam as *mut Vec<(i64, isize)>);
            if IsWindowVisible(hwnd) != 0 && GetWindow(hwnd, 4).is_null() {
                // GW_OWNER = 4: no owner (top-level main window)
                if process_exe_of_hwnd(hwnd).starts_with("darktable") {
                    let mut r = Rect { left: 0, top: 0, right: 0, bottom: 0 };
                    GetWindowRect(hwnd, &mut r);
                    let area = (r.right - r.left) as i64 * (r.bottom - r.top) as i64;
                    found.push((area, hwnd as isize));
                }
            }
        }
        1
    }

    pub fn find_darktable_window() -> Option<*mut c_void> {
        let mut found: Vec<(i64, isize)> = Vec::new();
        unsafe {
            EnumWindows(enum_proc, &mut found as *mut Vec<(i64, isize)> as isize);
        }
        found
            .into_iter()
            .max_by_key(|(area, _)| *area)
            .map(|(_, h)| h as *mut c_void)
    }

    /// Make `hwnd` an owned window of darktable's main window (always above it),
    /// keeping our own taskbar button via WS_EX_APPWINDOW.
    pub fn own_by_darktable(hwnd: *mut c_void) -> bool {
        let Some(dt) = find_darktable_window() else { return false; };
        unsafe {
            SetWindowLongPtrW(hwnd, -8, dt); // GWLP_HWNDPARENT
            let ex = GetWindowLongPtrW(hwnd, -20) as isize; // GWL_EXSTYLE
            SetWindowLongPtrW(hwnd, -20, (ex | 0x00040000) as *mut c_void); // WS_EX_APPWINDOW
            true
        }
    }

    pub struct FrontKeeper {
        hwnd: *mut c_void,
        t0: Instant,
        user_input_seen: bool,
        was_hovered: bool,
    }

    impl FrontKeeper {
        pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
            use raw_window_handle::{HasWindowHandle, RawWindowHandle};
            let hwnd = cc
                .window_handle()
                .ok()
                .and_then(|h| match h.as_raw() {
                    RawWindowHandle::Win32(w) => Some(w.hwnd.get() as *mut c_void),
                    _ => None,
                })
                .unwrap_or(std::ptr::null_mut());
            if !hwnd.is_null() {
                own_by_darktable(hwnd);
                bring_to_front(hwnd);
            }
            Self {
                hwnd,
                t0: Instant::now(),
                user_input_seen: false,
                was_hovered: false,
            }
        }

        pub fn tick(&mut self, ctx: &egui::Context) {
            if self.hwnd.is_null() {
                return;
            }
            let (hovered, pressed) = ctx.input(|i| {
                let hovered = i.pointer.hover_pos().is_some();
                let pressed = i.pointer.any_down()
                    || i.events.iter().any(|e| {
                        matches!(
                            e,
                            egui::Event::Key { pressed: true, .. }
                                | egui::Event::PointerButton { pressed: true, .. }
                        )
                    });
                (hovered, pressed)
            });
            if pressed {
                self.user_input_seen = true;
            }
            let entered = hovered && !self.was_hovered;
            self.was_hovered = hovered;
            if entered && !is_foreground(self.hwnd) {
                bring_to_front(self.hwnd);
            }
            let in_grace = self.t0.elapsed().as_millis() < 3000;
            if in_grace {
                if !self.user_input_seen
                    && !is_foreground(self.hwnd)
                    && cursor_over_window(self.hwnd)
                {
                    bring_to_front(self.hwnd);
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
            }
        }
    }
}

#[cfg(windows)]
pub use win::FrontKeeper;

#[cfg(not(windows))]
pub struct FrontKeeper;

#[cfg(not(windows))]
impl FrontKeeper {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self
    }
    pub fn tick(&mut self, _ctx: &egui::Context) {}
}
