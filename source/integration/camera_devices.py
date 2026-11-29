"""Read Windows camera names in OpenCV's backend index order without starting capture."""

from contextlib import contextmanager
import ctypes as C
import struct
from ctypes import wintypes as W

CAP_DSHOW = 700
CAP_MSMF = 1400
HRESULT = C.c_long
UINT32 = C.c_uint32
POINTER = C.c_void_p


class _Guid(C.Structure):
    _fields_ = [("d1", UINT32), ("d2", C.c_uint16), ("d3", C.c_uint16), ("d4", C.c_ubyte * 8)]


def _guid(value):
    first, second, third, fourth, fifth = value.split("-")
    return _Guid.from_buffer_copy(
        struct.pack("<IHH", int(first, 16), int(second, 16), int(third, 16))
        + bytes.fromhex(fourth + fifth)
    )


class _VariantValue(C.Union):
    _fields_ = [("bstr", POINTER), ("record", POINTER * 2), ("int64", C.c_int64)]


class _Variant(C.Structure):
    _fields_ = [("vt", W.WORD), ("reserved", W.WORD * 3), ("data", _VariantValue)]


def _function(library, name, result, *parameters):
    function = getattr(library, name)
    function.argtypes = parameters
    function.restype = result
    return function


def _method(interface, slot, result, *parameters):
    table = C.cast(interface, C.POINTER(C.POINTER(POINTER))).contents
    return C.WINFUNCTYPE(result, POINTER, *parameters)(table[slot])


def _check(result, action):
    if result < 0:
        raise RuntimeError(f"{action}失败（0x{result & 0xffffffff:08X}）。")


def _release(interface):
    if interface:
        _method(interface, 2, W.ULONG)(interface)


def _list_dshow(ole):
    create = _function(
        ole, "CoCreateInstance", HRESULT, C.POINTER(_Guid), POINTER, W.DWORD,
        C.POINTER(_Guid), C.POINTER(POINTER)
    )
    system_enum, enumerator, context = POINTER(), POINTER(), POINTER()
    _check(create(
        C.byref(_guid("62be5d10-60eb-11d0-bd3b-00a0c911ce86")), None, 1,
        C.byref(_guid("29840822-5b84-11d0-bd3b-00a0c911ce86")), C.byref(system_enum)
    ), "初始化 DirectShow")
    try:
        result = _method(
            system_enum, 3, HRESULT, C.POINTER(_Guid), C.POINTER(POINTER), W.DWORD
        )(system_enum, C.byref(_guid("860bb310-5d01-11d0-bd3b-00a0c911ce86")), C.byref(enumerator), 0)
        _check(result, "枚举 DirectShow 相机")
        if not enumerator:
            return []
        _check(_function(ole, "CreateBindCtx", HRESULT, W.DWORD, C.POINTER(POINTER))(0, C.byref(context)),
               "初始化 DirectShow 设备信息")
        next_moniker = _method(enumerator, 3, HRESULT, W.ULONG, C.POINTER(POINTER), C.POINTER(W.ULONG))
        free = _function(ole, "CoTaskMemFree", None, POINTER)
        clear_variant = _function(C.WinDLL("oleaut32"), "VariantClear", HRESULT, C.POINTER(_Variant))
        property_bag_id = _guid("55272a00-42cb-11ce-8135-00aa004bb851")

        def property_text(bag, key):
            result = _Variant()
            try:
                read = _method(bag, 3, HRESULT, W.LPCWSTR, C.POINTER(_Variant), POINTER)
                if read(bag, key, C.byref(result), None) >= 0 and result.vt == 8 and result.data.bstr:
                    return C.wstring_at(result.data.bstr)
                return ""
            finally:
                clear_variant(C.byref(result))

        cameras = []
        index = -1
        while True:
            moniker = POINTER()
            result = next_moniker(enumerator, 1, C.byref(moniker), None)
            _check(result, "读取 DirectShow 设备")
            if result != 0:
                return cameras
            index += 1
            bag, display = POINTER(), POINTER()
            try:
                bind_storage = _method(moniker, 9, HRESULT, POINTER, POINTER, C.POINTER(_Guid),
                                       C.POINTER(POINTER))
                if bind_storage(moniker, context, None, C.byref(property_bag_id), C.byref(bag)) < 0:
                    continue
                # Keep the native ordinal used by OpenCV getDevice() even when a moniker cannot be read.
                name = property_text(bag, "FriendlyName") or property_text(bag, "Description")
                path = property_text(bag, "DevicePath")
                if not path:
                    get_display_name = _method(moniker, 20, HRESULT, POINTER, POINTER, C.POINTER(POINTER))
                    if get_display_name(moniker, context, None, C.byref(display)) >= 0 and display:
                        path = C.wstring_at(display)
                cameras.append((index, name or f"相机 {index}", path))
            finally:
                if display:
                    free(display)
                _release(bag)
                _release(moniker)
    finally:
        _release(context)
        _release(enumerator)
        _release(system_enum)


def _list_msmf(ole):
    mfplat, mf = C.WinDLL("mfplat"), C.WinDLL("mf")
    startup = _function(mfplat, "MFStartup", HRESULT, W.ULONG, W.DWORD)
    shutdown = _function(mfplat, "MFShutdown", HRESULT)
    create_attributes = _function(mfplat, "MFCreateAttributes", HRESULT, C.POINTER(POINTER), UINT32)
    enum_devices = _function(mf, "MFEnumDeviceSources", HRESULT, POINTER,
                             C.POINTER(C.POINTER(POINTER)), C.POINTER(UINT32))
    free = _function(ole, "CoTaskMemFree", None, POINTER)
    attr, devices, count = POINTER(), C.POINTER(POINTER)(), UINT32()
    _check(startup(0x00020070, 0), "初始化 Media Foundation")
    try:
        _check(create_attributes(C.byref(attr), 1), "初始化相机枚举属性")
        _check(_method(attr, 24, HRESULT, C.POINTER(_Guid), C.POINTER(_Guid))(
            attr, C.byref(_guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")),
            C.byref(_guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f"))
        ), "设置视频采集类型")
        _check(enum_devices(attr, C.byref(devices), C.byref(count)), "枚举 Media Foundation 相机")
        friendly_name = _guid("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
        symbolic_link = _guid("58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f")

        def attribute_text(device, key):
            text, length = POINTER(), UINT32()
            read = _method(device, 13, HRESULT, C.POINTER(_Guid), C.POINTER(POINTER), C.POINTER(UINT32))
            try:
                if read(device, C.byref(key), C.byref(text), C.byref(length)) >= 0 and text:
                    return C.wstring_at(text, length.value)
                return ""
            finally:
                if text:
                    free(text)

        return [
            (index, attribute_text(devices[index], friendly_name) or f"相机 {index}",
             attribute_text(devices[index], symbolic_link))
            for index in range(count.value)
        ]
    finally:
        if devices:
            for index in range(count.value):
                _release(devices[index])
            free(devices)
        _release(attr)
        shutdown()


@contextmanager
def camera_apartment(mode=2):
    """Keep COM initialized on the thread that owns a camera."""
    ole = C.WinDLL("ole32")
    initialize = _function(ole, "CoInitializeEx", HRESULT, POINTER, W.DWORD)
    uninitialize = _function(ole, "CoUninitialize", None)
    result = initialize(None, mode)
    if result != -2147417850:  # RPC_E_CHANGED_MODE
        _check(result, "初始化相机 COM")
    try:
        yield ole
    finally:
        if result >= 0:
            uninitialize()


def list_native_cameras(backend):
    """Enumerate backend-local indices and names without opening video streams."""
    if backend not in (CAP_DSHOW, CAP_MSMF):
        raise ValueError(f"无可用的 Windows 相机枚举方式：{backend}")
    try:
        with camera_apartment(2 if backend == CAP_DSHOW else 0) as ole:
            return (_list_dshow if backend == CAP_DSHOW else _list_msmf)(ole)
    except OSError as error:
        raise RuntimeError(f"无法加载 Windows 相机枚举组件：{error}") from error
