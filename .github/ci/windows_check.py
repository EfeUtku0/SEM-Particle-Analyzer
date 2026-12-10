"""Checks the Windows build job runs (see .github/workflows/windows-build.yml).

    python windows_check.py analyze     --app DIR --image IMG --out JSON
    python windows_check.py seed        --app DIR --images DIR --work DIR --out JSON
    python windows_check.py fingerprint --app DIR --out JSON
    python windows_check.py compare     --before JSON --after JSON
    python windows_check.py selftest    --log FILE --source JSON
    python windows_check.py firstrun    --data DIR

`--app` is the app/ folder of the code to run: the released version's for
`seed`, so the data the new build opens is exactly what a user of that version
has on disk. The data folder is %APPDATA%\\SEM Particle Analyzer, as in the app.
"""
import argparse
import json
import os
import re
import shutil
import sys


def use_app(app_dir):
    sys.path.insert(0, os.path.abspath(app_dir))


def data_dir():
    import paths          # the app's own answer (needs use_app first)
    return paths.data_dir()


def fail(msg):
    print("FAIL", msg)
    sys.exit(1)


def stats_of(a):
    s = a.stats()
    return {"count": int(s["count_total"]), "mean": round(float(s["mean"])),
            "solid": int(s["n_solid"])}


# ---------------------------------------------------------------- analyze
def cmd_analyze(args):
    use_app(args.app)
    from analyze import analyze_image
    res = stats_of(analyze_image(args.image))
    print("SOURCE:", res)
    with open(args.out, "w") as f:
        json.dump(res, f)


# ---------------------------------------------------------------- seed
def cmd_seed(args):
    """Use the app the way a user would: open it on a fresh data folder (the
    first launch seeds the example photos), add a folder of photos, analyse one
    for real, correct one particle by hand, remove one photo from the library,
    then save the way closing the window does."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    use_app(args.app)
    from PySide6 import QtCore, QtWidgets
    import analyze
    import gui

    # a folder and file names with Turkish letters, as users name them
    work = os.path.join(args.work, "SEM verisi ğüşıöç İ")
    os.makedirs(work, exist_ok=True)
    src = {n: os.path.join(args.images, n) for n in
           ("example-5-mixed.jpeg", "example-1-janus.jpeg", "example-2-stripe.jpeg")}
    a_path = os.path.join(work, "ölçüm 5.jpeg")
    b_path = os.path.join(work, "silinecek 1.jpeg")
    c_path = os.path.join(work, "şerit 2.jpeg")
    for s, d in zip(src.values(), (a_path, b_path, c_path)):
        shutil.copy2(s, d)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    QtWidgets.QMessageBox.question = staticmethod(
        lambda *a, **k: QtWidgets.QMessageBox.Yes)
    w = gui.MainWindow()
    out = {}

    def run():
        try:
            folder = w._make_folder_item("Deney ç 1")
            w.tree.addTopLevelItem(folder)
            items = {}
            for p in (a_path, b_path, c_path):
                items[p] = w._make_image_item(p)
                folder.addChild(items[p])
            a = analyze.analyze_image(a_path)
            w.results[a_path] = a
            w.chosen[a_path] = []
            pid = a.particles[0].id
            w.class_overrides.setdefault(a_path, {})[pid] = "undercooled"
            for p in (b_path, c_path):
                w.results[p] = analyze.Analysis(
                    image=os.path.basename(p), nm_per_px=1.0, scale_label="",
                    particles=[], path=p)
                w.chosen[p] = []
            w._remove_items([items[b_path]])
            if b_path in w._all_paths():
                raise RuntimeError("the removed photo is still a row")
            if b_path not in w.results:
                raise RuntimeError("removing the row dropped its analysis")
            w._save_library()
            w._save_session()
            out.update({"a": a_path, "b_removed": b_path, "c": c_path,
                        "a_stats": stats_of(a), "override": [a_path, pid]})
        except Exception:
            import traceback
            traceback.print_exc()
            out["error"] = True
        finally:
            app.quit()

    w.show()
    QtCore.QTimer.singleShot(4000, run)   # after _boot has restored the library
    app.exec()
    if out.get("error") or "a" not in out:
        fail("seeding did not finish")
    print("SEEDED:", json.dumps(out, ensure_ascii=False))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)


# ---------------------------------------------------------------- fingerprint
def library_rows(nodes):
    rows = []
    for n in nodes:
        if n.get("type") == "image":
            rows.append(n["path"])
        else:
            rows += library_rows(n.get("children", []))
    return rows


def cmd_fingerprint(args):
    """What is on disk, read straight from the files (no window)."""
    use_app(args.app)
    import pickle
    import analyze  # noqa: F401  (the session pickles analyze.Analysis)
    d = data_dir()
    sp = os.path.join(d, "session.pkl")
    with open(sp, "rb") as f:
        data = pickle.load(f)
    with open(os.path.join(d, "library.json"), encoding="utf-8") as f:
        lib = json.load(f)
    res = {
        "session_mtime": os.path.getmtime(sp),
        "version": data.get("version"),
        "results": {k: len(v.particles) for k, v in data["results"].items()},
        "overrides": {k: {str(i): c for i, c in v.items()}
                      for k, v in data.get("class_overrides", {}).items()},
        "rows": library_rows(lib.get("tree", [])),
        "files": sorted(os.listdir(d)),
    }
    print("FINGERPRINT:", json.dumps(res, ensure_ascii=False, indent=1))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)


# ---------------------------------------------------------------- compare
def cmd_compare(args):
    with open(args.before, encoding="utf-8") as f:
        before = json.load(f)
    with open(args.after, encoding="utf-8") as f:
        after = json.load(f)
    with open(args.seed, encoding="utf-8") as f:
        seed = json.load(f)
    bad = []

    def check(cond, msg):
        print(("  ok   " if cond else "  FAIL ") + msg)
        if not cond:
            bad.append(msg)

    check(after["session_mtime"] > before["session_mtime"],
          "the new build saved the session on close (file rewritten)")
    check(after["version"] == 3, f"session version 3 (got {after['version']})")
    check(set(after["results"]) == set(before["results"]),
          f"every analysis is still there ({len(after['results'])}/"
          f"{len(before['results'])})")
    for k, n in before["results"].items():
        check(after["results"].get(k) == n,
              f"{os.path.basename(k)}: {n} particles kept "
              f"(now {after['results'].get(k)})")
    check(after["overrides"] == before["overrides"],
          "hand corrections kept")
    check(seed["b_removed"] not in after["rows"],
          "the photo removed in the old version stays removed")
    check(seed["b_removed"] in after["results"],
          "…and its analysis is kept for when it is put back")
    check(after["rows"] == before["rows"],
          f"library rows unchanged ({len(after['rows'])} rows)")
    if bad:
        fail(f"{len(bad)} check(s) failed")
    print("UPGRADE OK")


# ---------------------------------------------------------------- selftest
def cmd_selftest(args):
    with open(args.log, encoding="utf-8", errors="replace") as f:
        log = f.read()
    print(log[-3000:])
    if "SELFTEST OK" not in log:
        fail("the packaged self-test did not finish")
    if "Traceback" in log:
        fail("the self-test log holds a traceback")
    m = re.search(r"SELFTEST: (\d+) particles, mean (\d+) nm, det \S+, solid (\d+)",
                  log)
    if not m:
        fail("no SELFTEST line")
    got = {"count": int(m[1]), "mean": int(m[2]), "solid": int(m[3])}
    with open(args.source) as f:
        src = json.load(f)
    print("packaged:", got, " source:", src)
    if got != src:
        fail("the packaged build measures differently from the source")
    print("PACKAGED == SOURCE")


# ---------------------------------------------------------------- firstrun
def cmd_firstrun(args):
    d = args.data
    lib = os.path.join(d, "library.json")
    if not os.path.exists(lib):
        fail("no library.json after the first launch")
    with open(lib, encoding="utf-8") as f:
        rows = library_rows(json.load(f).get("tree", []))
    ex = os.path.join(d, "Examples")
    n = len(os.listdir(ex)) if os.path.isdir(ex) else 0
    print(f"rows {len(rows)}, example files {n}")
    if n != 8 or len(rows) != 8:
        fail("the first launch should hold the 8 example photos")
    log = os.path.join(d, "sem.log")
    if os.path.exists(log):
        with open(log, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if "Traceback" in text:
            print(text[-3000:])
            fail("sem.log holds a traceback")
    print("FIRST RUN OK")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--app"); p.add_argument("--image"); p.add_argument("--out")
    p = sub.add_parser("seed")
    p.add_argument("--app"); p.add_argument("--images"); p.add_argument("--work")
    p.add_argument("--out")
    p = sub.add_parser("fingerprint")
    p.add_argument("--app"); p.add_argument("--out")
    p = sub.add_parser("compare")
    p.add_argument("--before"); p.add_argument("--after"); p.add_argument("--seed")
    p = sub.add_parser("selftest")
    p.add_argument("--log"); p.add_argument("--source")
    p = sub.add_parser("firstrun")
    p.add_argument("--data")
    args = ap.parse_args()
    globals()["cmd_" + args.cmd](args)


if __name__ == "__main__":
    main()
