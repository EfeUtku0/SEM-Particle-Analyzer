"""SEM Particle Analyzer — desktop GUI (light theme).

Load SEM micrographs, auto-read the scale bar, segment particles with Cellpose,
measure diameters and (on CBS images) classify solid vs flat particles. Select
one or several images to get per-image or pooled (combined) results, shown as a
histogram + data panel directly in the app.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_MAC_WANTS_LAYER", "1")
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except Exception:
    pass

from PySide6 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap  # noqa: F401  (sets model paths / SSL before heavy imports)
from ui_theme import STYLE, _checkmark_png, keys
from window_library import LibraryPanel
from window_results import ResultsPanel
from window_particle_edit import ParticleEditor
from window_review import ReviewFlow
from window_training import TrainingMode
from window_analysis import AnalysisFlow
from session_store import SessionStore
from window_layout import WindowLayout


# The window is assembled from one mixin per area of the app. They are not
# independent objects — every one of them reaches across the whole window (the
# status bar, the tree, the results panel), so handing each a slice of state
# would only move the coupling somewhere less obvious. Splitting them by
# SUBJECT keeps each file readable on its own while `self` stays one window.
# None of them defines __init__ or overrides another's methods, so the order
# below is for reading, not for resolution.


def _prewarm_in_background(mpl_ready=None):
    """Import the drawing libraries on a background thread once the window is up.

    They are kept out of startup on purpose (see charts.py and analyze.py), but
    that moved the cost onto the FIRST photo clicked: matplotlib 0.5 s,
    scikit-image 0.3 s and the first chart, about 1 s in which the window did
    not respond (measured 2026-09-24). Loading them while the user is still
    looking at the library pays it where nobody waits. Imports only: they are
    safe to race with the main thread (the import lock serialises them), which
    the font baking in fonts.py would not be.

    `mpl_ready` is set once matplotlib is in (or failed to load). The chart of
    the photo restored at startup waits for it instead of importing matplotlib
    itself: on a COLD launch (first after a restart, nothing in the disk cache)
    that import takes seconds, and the main thread used to sit on the import
    lock behind this thread for all of it — the beachball the user saw on every
    first open (measured 2026-12-09: 1.0–1.7 s frozen in source, longer in the
    bundle). A warm launch never showed it, which is why it hid so long."""
    import threading

    def work():
        try:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot  # noqa: F401
                import matplotlib.patches  # noqa: F401
            finally:
                if mpl_ready is not None:
                    mpl_ready.set()
            # the NAMES, not the packages: skimage loads lazily, so a bare
            # `import skimage.segmentation` loads nothing and the first click
            # still paid for scipy.ndimage and the rest
            from skimage.segmentation import find_boundaries  # noqa: F401
            from skimage.measure import regionprops  # noqa: F401
        except Exception:
            pass                        # the real import will report it

    threading.Thread(target=work, name="prewarm", daemon=True).start()


class _UpdateBridge(QtCore.QObject):
    """Carries the update check's answer from its thread to the GUI thread."""
    found = QtCore.Signal(str, str)        # version, release page


class _BodySplit(QtWidgets.QSplitter):
    """IMAGES | everything else, with the IMAGES width held at `want` pixels.

    QSplitter.setSizes is proportional — it rescales whatever it is given to
    the splitter's width at that moment, and before the window is shown that
    width is not the real one. So the wanted width is kept as a number and
    re-asserted on every resize; a drag by the user simply changes the number.
    """

    def __init__(self, want):
        super().__init__(QtCore.Qt.Horizontal)
        self.want = int(want)
        self.splitterMoved.connect(self._dragged)

    def _dragged(self, *_):
        self.want = self.sizes()[0]

    def set_left(self, w):
        self.want = int(w)
        self._assert()

    def _assert(self):
        room = self.width() - self.handleWidth() - self.want
        if self.count() == 2 and room > 0 and self.sizes()[0] != self.want:
            self.setSizes([self.want, room])

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._assert()


class MainWindow(LibraryPanel,      # the IMAGES panel: import, file, sort, search
                 ResultsPanel,      # the RESULTS panel and the preview redraw
                 ParticleEditor,    # click tools: view-only per-particle fixes
                 ReviewFlow,        # the contact-sheet review round
                 TrainingMode,      # labelling, the training panel, retraining
                 AnalysisFlow,      # the Analyze queue and its worker handover
                 SessionStore,      # session.pkl, and an orderly shutdown
                 WindowLayout,      # builds the widgets (no behaviour of its own)
                 QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SEM Particle Analyzer")
        self.setMinimumSize(1380, 640)   # keeps the View bar (incl. Training) from clipping
        self.setAcceptDrops(True)

        self._init_state()
        tbw = self._build_toolbar()
        leftw = self._build_left_panel()
        midw = self._build_middle_panel()
        self._build_results_panel()
        self._wire_shortcuts()


        # 3-column layout; middle (image) flexes so the window fits any screen.
        # The edge between IMAGES and the photo can be dragged: the names in
        # that panel are long, and how much of the photo's width they are worth
        # is the user's call. The handle is exactly as wide as the gap between
        # the other two columns, so the three cards keep their even spacing.
        GAP = 18
        rest = QtWidgets.QWidget()
        rest_lay = QtWidgets.QHBoxLayout(rest); rest_lay.setSpacing(GAP)
        rest_lay.setContentsMargins(0, 0, 0, 0)
        rest_lay.addWidget(midw, 1)
        rest_lay.addWidget(self.right_stack)
        self.body_split = _BodySplit(self.LEFT_W)
        self.body_split.setHandleWidth(GAP)
        self.body_split.setChildrenCollapsible(False)
        self.body_split.addWidget(leftw)
        self.body_split.addWidget(rest)
        self.body_split.setStretchFactor(0, 0)   # a wider window widens the photo,
        self.body_split.setStretchFactor(1, 1)   # never the list
        body = QtWidgets.QHBoxLayout(); body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.body_split)

        root = QtWidgets.QVBoxLayout(); root.setContentsMargins(16, 12, 16, 10); root.setSpacing(12)
        root.addWidget(tbw); root.addLayout(body, 1)
        central = QtWidgets.QWidget(); central.setLayout(root)
        self.setCentralWidget(central)

        # The 1380 floor above was tuned before the four pattern checkboxes
        # existed; the toolbar now needs more than that to lay out without
        # squeezing the centre group (which is what clips checkbox labels like
        # "Undercooled" / "Composite"). Read the toolbar's own natural width
        # instead of re-guessing a number each time it grows.
        needed_w = tbw.sizeHint().width() + 32  # root's left+right margins
        if needed_w > self.minimumWidth():
            self.setMinimumWidth(needed_w)

        self.status = self.statusBar()
        # a moving (indeterminate) bar shown while an analysis runs, so the app
        # never looks frozen during the slow first run — see _next
        self.busy = QtWidgets.QProgressBar()
        self.busy.setObjectName("busybar")
        self.busy.setRange(0, 0)               # indeterminate: animates on its own
        self.busy.setTextVisible(True)
        self.busy.setFixedWidth(280)
        self.busy.setVisible(False)
        self.status.addPermanentWidget(self.busy)
        self.status.showMessage(keys("Ready — select image(s) and press Analyze.  "
                                     "In the image: pinch / ⌘+scroll to zoom, ⌘0 to fit."))
        self._update_class_controls(None)
        # a click anywhere outside the size-range boxes lets go of them — without
        # this a QLineEdit keeps focus until you tab away, so you can never leave
        QtWidgets.QApplication.instance().installEventFilter(self)
        # the Dock icon brings a hidden window back (see _app_state_changed)
        QtWidgets.QApplication.instance().applicationStateChanged.connect(
            self._app_state_changed)
        # reserve the tile-block height once styling is applied
        QtCore.QTimer.singleShot(0, self._lock_stat_height)
        # The session is restored once the window has been SHOWN and drawn
        # properly — see showEvent / _settle_then_boot.
        self._booted = False

    def showEvent(self, e):
        super().showEvent(e)
        if not self._booted:
            self._booted = True
            QtCore.QTimer.singleShot(0, self._settle_then_boot)

    def _settle_then_boot(self):
        """Lay the window out and draw it ONCE, completely, before restoring
        the session — which holds the main thread for a second or so.

        It used to be a zero-timer queued in __init__, so it ran on the very
        first turn of the event loop, before the photo card had set its height
        (AspectCard does that in its own resize, one layout pass later). For
        that second the window showed the half-built layout: no photo, the
        "Change to …" grid stretched over the whole middle column (user
        report, 2026-09-27: "opens on a silly screen"). The layout needs two
        passes to settle (card width -> card height -> the rest), so it is run
        until nothing moves, then painted synchronously."""
        app = QtWidgets.QApplication.instance()
        lay = self.centralWidget().layout()
        for _ in range(4):
            lay.activate()
            app.sendPostedEvents()
            app.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
        self.repaint()
        # made before the restore: the chart it queues must find it (see
        # _prewarm_in_background and ResultsPanel._charts_waiting)
        import threading
        self._mpl_ready = threading.Event()
        self._boot()
        # …and only then load what the first click will need: racing the
        # restore for the interpreter just made both slower
        _prewarm_in_background(self._mpl_ready)
        # last, and late: one small request that must not compete with the
        # restore or the prewarm for the first seconds
        QtCore.QTimer.singleShot(3000, self._start_update_check)

    def _start_update_check(self):
        import update_check
        self._update_bridge = _UpdateBridge(self)
        self._update_bridge.found.connect(self._show_update)
        update_check.check_in_background(self._update_bridge.found.emit)

    def _show_update(self, version, url):
        self.update_btn.setText(f"Update · v{version}")
        from icons import set_icon
        set_icon(self.update_btn, "update", "#1f5c38", size=15, gap=5)
        self.update_btn.setToolTip("Opens the download page in your browser")
        self._update_url = url
        self.update_btn.show()

    def _open_update_page(self):
        url = getattr(self, "_update_url", None)
        if url:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))

    def _lock_stat_height(self):
        """Freeze the tile block to its tallest (3-row 'all') layout so the chart
        above it sits in the same place whether All or a single class is shown."""
        prev = self._stat_mode
        self._relayout_stats("all")
        self.stat_bar.setFixedHeight(self.stat_bar.sizeHint().height())
        self._stat_h_locked = True
        self._stat_mode = None            # force the real view to rebuild
        if prev is not None:
            self._update_stats()

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Quit:
            # ⌘Q / Dock Quit / logout: the close that follows is a real one
            # (see SessionStore.closeEvent — anything else only hides)
            self._quitting = True
        if ev.type() == QtCore.QEvent.MouseButtonPress:
            fw = self.focusWidget()
            if isinstance(fw, QtWidgets.QLineEdit):
                w = QtWidgets.QApplication.widgetAt(ev.globalPosition().toPoint())
                # clicked off the focused box (or on a non-input) -> release it
                if w is not fw and not isinstance(w, QtWidgets.QLineEdit):
                    fw.clearFocus()
        return super().eventFilter(obj, ev)


def _log_when_windowless():
    """A windowed Windows build (console=False) has no stdout/stderr: print()
    goes nowhere and a traceback is lost. Send both to a log in the data
    folder instead (the previous run's stays as sem.log.1), which is also where
    the self-test result can be read."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        from paths import data_dir
        log = os.path.join(data_dir(), "sem.log")
        if os.path.exists(log):
            os.replace(log, log + ".1")
        f = open(log, "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f
    except OSError:
        pass


def main():
    _log_when_windowless()
    # headless self-test for verifying the packaged bundle end-to-end
    if os.environ.get("SEMPA_SELFTEST"):
        from analyze import analyze_image
        from charts import render_report
        a = analyze_image(os.environ["SEMPA_SELFTEST"])
        s = a.stats()
        print(f"SELFTEST: {s['count_total']} particles, mean {s['mean']:.0f} nm, "
              f"det {a.detector}, solid {s['n_solid']}")
        render_report(a)
        # the export path too: baked UI/title faces, the size-range card and
        # the Display P3 tag are all things a frozen build can lose
        img = render_report(a, stats=True, title="Self-test",
                            size_range=(s["mean"], None))
        out = os.environ.get("SEMPA_SELFTEST_OUT")
        if out:
            from export_files import save_png
            save_png(img, out)
            print(f"SELFTEST export -> {out}")
        print("SELFTEST OK")
        return

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("SEM Particle Analyzer")
    # NOTE (crash fix, 2026-07-30): Source Serif 4 used to be registered here
    # "for the report figure" — but the report goes through matplotlib, which
    # gets the file via fonts.matplotlib_family() and its own font manager, so Qt
    # never needed it: no widget and no QSS rule names the family. What the
    # registration DID do was put a VARIABLE font (SourceSerif4.ttf has wght and
    # opsz axes) into Qt's font database, and seven of the app's ten recorded
    # crashes are a SIGSEGV at the same bogus address (0x100000000) inside
    # CoreText's CTFontCopyVariationAxes / CopyLocalizedFontNameInternal, reached
    # from QCoreTextFontEngine::init() while Qt was merely laying out a QLabel or
    # shaping text — i.e. CoreText reading variation data that is no longer
    # mapped. Registering nothing variable removes that whole path. If a Qt
    # widget ever needs the serif face, register a STATIC instance of it (see
    # fonts._bake_sf_instances for how), never the variable file.
    # The controls keep the native look (SF Pro), but as STATIC faces baked from
    # the system font — handing Qt the variable original crashes inside CoreText
    # (see fonts.qt_ui_family). Falls back to whatever Qt picked if baking fails.
    # (fonts.qt_ui_family() would swap in static faces baked from the system font
    # — see its docstring. NOT called here: Qt does not match Bold/Semibold to
    # application fonts, so its own self-check refuses the family anyway, and
    # baking three faces would cost ~5 s on a first launch for nothing.)
    f = app.font()
    # 13 pt on macOS is 13 px, which every size in the QSS is tuned to; Windows
    # counts points at 96 dpi, where 13 pt would be 17 px and overflow the panels.
    if sys.platform == "darwin":
        f.setPointSize(13)
    else:
        f.setPixelSize(13)
    app.setFont(f)
    check = _checkmark_png().replace("\\", "/")
    check_off = _checkmark_png(off=True).replace("\\", "/")
    app.setStyleSheet(STYLE.replace("CHECKMARK_OFF", check_off)
                           .replace("CHECKMARK", check))
    w = MainWindow()
    # open at a size that fits the user's screen, centred
    avail = app.primaryScreen().availableGeometry()
    W = min(1420, avail.width() - 60)
    H = min(820, avail.height() - 60)
    w.resize(W, H)
    w.move(avail.center() - w.rect().center())
    w.show()
    # launching a plain script from Terminal often leaves the window behind
    # other apps on macOS (it never becomes "key"). raise_()/activateWindow()
    # called immediately can be ignored by the window server before the window
    # is actually mapped, so retry once on the next event-loop tick too.
    w.raise_()
    w.activateWindow()
    QtCore.QTimer.singleShot(0, lambda: (w.raise_(), w.activateWindow()))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
