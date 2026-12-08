import json, os, sys, traceback
from pathlib import Path
qa = Path(os.environ["XQ_QA"])
sys.path.insert(0, os.environ["QA_SOURCE"])
os.environ["LOCALAPPDATA"] = str(qa/"data")
try:
    import tkinter as tk
    from robot import operation_log as log
    from robot.operation_history import History
    from robot.operation_panel import Panel, COPIES
    from test_execution_sync import check, transfer_checks, model, Handle, replace, H9, G7
    from time import monotonic, sleep

    report = {"motion": check()["checks"], "routes": list(transfer_checks())}
    from types import SimpleNamespace
    from tkinter import messagebox
    from robot import vacuum_control as vacuum
    from robot.chess_transfer import transfer
    from robot.usb_hid import HidPort
    arm, board, _, _ = model()
    handle = Handle()
    arm.control.lease = SimpleNamespace(claim=lambda: None)
    arm.serial = HidPort(b"audit test")
    arm.serial._handle = handle
    arm.link_ready = arm.connecting = True
    arm.show_status = lambda *_: None
    arm.motion_pending = lambda: False
    arm.cancel_motion.wait = lambda _: arm.cancel_motion.is_set()
    with replace(messagebox, "askyesno", lambda *_a, **_kw: True):
        arm.resume_motion()
        moving = log.Task("手动搬运", start="H9", target="G7")
        with moving.activate():
            moving.state("RUNNING")
            route=transfer(board.xyz(H9,board.heights[0]),board.xyz(G7,board.heights[1]))
            for message in ("chess prepare "+json.dumps(route), "chess step 0", "chess step 1"):
                arm.do_command(log.wire_command(message))
            log.event("vision_result", status="VERIFIED", test_fixture=True)
            moving.state("SUCCEEDED")
    root=tk.Tk()
    root.geometry("960x720")
    tk.Frame(root,height=20).pack()
    face=tk.Frame(root,width=960,height=720)
    face.pack_propagate(False)
    face.pack()
    console=tk.Text(face,height=6)
    console.pack()
    log.attach(root)
    p=Panel(root,console)
    root.update()
    assert p.heading.winfo_ismapped()
    p.toggle_button.invoke()
    task=log.Task("手动搬运",start="H9",target="G7")
    with task.activate():
        task.state("RUNNING")
        command=log.wire_command("chess step 0 track")
        payload,_,header=command.rpartition(" @audit=")
        base, meta=log.take_wire_context("@audit="+header+" "+payload)
        assert base=="chess step 0 track" and meta[0]==task.id
        with log.scope(*meta):
            import logging
            logging.getLogger("Robot").debug("HID OUT %s (%s/64 bytes)","$DST!",-1)
        task.state("FAILED",error="测试回执")
    start=monotonic()
    for i in range(6500):
        log.event("stress", progress=i)
    report["enqueue_6500_seconds"]=round(monotonic()-start,4)
    log.writer.queue.join()
    h=History()
    while h.sync():pass
    assert len(list(h.query({"keyword":"stress"})))==6500
    match=list(h.query({"task_id":task.id,"errors":True}))
    assert len(match)==2 and any(row["details"].get("written_bytes")==-1 for _,row in match)
    assert h.task_summary(task.id)[1]=="FAILED"
    chain=[row for _,row in h.query({"task_id":moving.id})]
    kinds={row["event_type"] for row in chain}
    assert {"control_request","control_reply","hid_report","pose_started","pump_grip","pump_release","vision_result"} <= kinds, kinds
    assert all(row["task_id"] == moving.id for row in chain)
    assert len({row["event_id"] for row in chain}) == len(chain)
    assert all(row["parent_event_id"] in {other["event_id"] for other in chain} for row in chain if row["parent_event_id"])
    report["h9_g7_trace_events"]=len(chain)
    report["h9_g7_trace_kinds"]=sorted(kinds)
    h.close()
    p.values["task_id"].set(task.id)
    p.search()
    def wait(pred):
        end=monotonic()+12
        while monotonic()<end:
            root.update()
            if pred():return
            sleep(.02)
        raise AssertionError((p.status.get(),p.health.get()))
    wait(lambda:len(p.rows)>=4)
    chosen=next(i for i,r in p.rows.items() if r["event_type"]=="hid_report")
    p.tree.selection_set(chosen)
    p.copy_selected()
    assert "-1/64" in root.clipboard_get()
    for mode in COPIES[1:]:
        root.clipboard_clear()
        p.copy_kind.set(mode)
        p.copy()
        def available():
            try:return bool(root.clipboard_get())
            except tk.TclError:return False
        wait(available)
        copied=root.clipboard_get()
        if mode in (COPIES[1],COPIES[4],COPIES[5]):
            assert task.id in copied and "-1/64" in copied
        assert "session_id=" in copied
    p.set_height(12)
    assert int(p.tree["height"])==12
    p.toggle_button.invoke()
    root.update()
    assert not p.frame.winfo_manager()
    report.update(clipboard_modes=len(COPIES), terminal="FAILED", indexed_stress_events=6500,
                  task_error_events=len(match), physical_io=False)
    root.destroy()
    (qa/"result.json").write_text(json.dumps(report, ensure_ascii=False,indent=2),encoding="utf-8")
except Exception:
    (qa/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
