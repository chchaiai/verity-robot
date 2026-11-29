"""Drive the pump on S3 and the vent valve on S4 during paired chess transfers."""
import logging
import tkinter as tk
from tkinter import ttk

LOG = logging.getLogger("Robot")
SEAL = b"{#004P1000T0200!}"
PUMP_ON = b"{#003P2000T0200!}"
PUMP_OFF = b"{#003P1000T0200!}"
VENT = b"{#004P2200T0200!}"
VALVE_REST = b"{#004P1500T0100!}"

def grip(controller):
    controller.write_pwm(SEAL)
    controller.motion_wait(.21)
    with controller.wire_lock:
        controller.require_motion()
        # Mark before writing: a driver may report failure after transmitting a packet.
        controller._vacuum_port = controller.serial
        controller.write_pwm(PUMP_ON)
    LOG.info("吸子：已向 PIN4 发出密封指令，PIN3 开泵")
    controller.motion_wait(.6)

def release(controller):
    with controller.wire_lock:
        controller.write_pwm(PUMP_OFF)
        controller._vacuum_port = None
    controller.motion_wait(.21)
    with controller.wire_lock:
        controller.require_motion()
        controller._vent_port = controller.serial
        controller.write_pwm(VENT)
    controller.motion_wait(.35)
    with controller.wire_lock:
        controller.write_pwm(VALVE_REST)
        controller._vent_port = None
    controller.motion_wait(.11)
    LOG.info("放子：PIN3 已发送关泵指令，PIN4 已发送泄压与复位指令")

def stop_outputs(controller):
    # While carrying, only turn off the pump. If interrupted during venting, finish
    # the valve reset. Never start a vent at the point where a move was interrupted.
    with controller.wire_lock:
        for state,command in (("_vacuum_port",PUMP_OFF),("_vent_port",VALVE_REST)):
            port = getattr(controller,state,None)
            if port is None:
                continue
            if port is not controller.serial or not port.isOpen():
                setattr(controller,state,None)
                controller.ui_events.put(("设备已断开，泵阀状态待确认，请检查驱动板电源。",None,None))
                continue
            try:
                packet = command + b"\n"
                if port.write(packet) != len(packet):
                    raise OSError("泵阀停止指令写入不完整")
            except OSError as error:
                controller.fail_link(error)
                controller.ui_events.put(("泵阀停止指令发送失败，请检查驱动板电源。",None,None))
                LOG.warning("泵阀停止指令失败：%s", error)
            else:
                setattr(controller,state,None)
                LOG.info("搬运中断，已发送 %s",command)

def stationary_test(controller):
    def run():
        try:
            grip(controller)
            controller.motion_wait(2.)
            release(controller)
        finally:
            stop_outputs(controller)
    return controller.run_motion("原地吸放测试", run,
        lambda _:controller.show_status("吸放指令已发送。请核对吸盘是否先吸住棋子，再松开。"))

def install(namespace):
    cls = namespace["RobotSerialPortWindow"]
    old_plan, old_pick, old_down = cls.execute_plan, cls.suckup, cls.suckdown
    old_send, old_stop, old_poll = cls.sendmsg, cls._send_stop, cls.poll_flow

    def execute_plan(self, operations):
        self._automatic_vacuum = True
        try:
            return old_plan(self, operations)
        finally:
            try:
                stop_outputs(self)
            finally:
                self._automatic_vacuum = False

    def pick(self):
        if getattr(self, "_automatic_vacuum", False):
            return grip(self)
        return old_pick(self)

    def down(self):
        if getattr(self, "_automatic_vacuum", False):
            return release(self)
        return old_down(self)

    def sendmsg(self, engine0, engine1, engine2, engine3, run_time):
        if engine3 is not None and getattr(self, "_vacuum_port", None) is None:
            return old_send(self, engine0, engine1, engine2, engine3, run_time)
        # S3 is the pump on this controller. Joint moves address S0, S1 and S2 only.
        duration = max(0,min(round(run_time),9999))
        fields = "".join(f"#{axis:03d}P{round(pulse):04d}T{duration:04d}!"
                         for axis,pulse in enumerate((engine0,engine1,engine2)))
        self.motion_wait(self.write_pwm(("{"+fields+"}\n").encode("ascii")))
    sendmsg.__defaults__ = old_send.__defaults__

    def stop(self):
        with self.wire_lock:
            try:
                return old_stop(self)
            finally:
                stop_outputs(self)

    def poll(self):
        run = getattr(self,"runbutton",None)
        button = getattr(self,"_vacuum_test_button",None)
        if run is not None and run.winfo_exists() and (button is None or not button.winfo_exists()):
            group = run.master
            children = group.pack_slaves()
            index = children.index(run) if run in children else 0
            if index and isinstance(children[index-1],tk.Label) and not children[index-1].cget("text"):
                children[index-1].pack_forget()
            button = ttk.Button(group, text="原地吸放测试（2 秒）", command=lambda:stationary_test(self))
            button.pack(before=run,pady=(4,2))
            self._vacuum_test_button = button
        return old_poll(self)

    cls.execute_plan, cls.suckup, cls.suckdown = execute_plan, pick, down
    cls.sendmsg, cls._send_stop, cls.poll_flow = sendmsg, stop, poll

