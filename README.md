# Verity Robot

Verity Robot 是一套以相机识别棋局、用机械臂取放棋子的中国象棋程序。本发布版以 2026-11-29 实机验证通过的版本为基础，更新了产品名称和入口。

## 启动对弈

1. 在 Windows 10 或 11 x64 上解压整个 ZIP 到可写的本地目录，预留约 6 GB 解压空间，并为下载文件另留空间。双击 `Start-VerityRobot.cmd`。运行所需的 Python、识别模型、Pikafish 与 NNUE 随包提供。
2. 打开「机械臂控制」，选择实际枚举的设备，连接后点「检查 USB 通信」。Windows 设置中允许桌面程序访问相机。
3. 首次换设备或场地时，核对舵机方向和限位，做九点校准和棋盘定位。使用 A4 自动标定时，把 `docs/校准板A4.pdf` 按实际尺寸打印，标定后移开校准纸。
4. 核对棋子顶面、取放高度、停靠点和收纳点。P3/P4 默认吸子 2500/2500 µs、放子 2500/1500 µs，需与接线匹配。先空载检查中心、四角和收纳路线，再试搬一枚棋子。
5. 点「一键停靠」，然后在机械臂控制窗口点「下棋&抓取」。选择相机和执方，棋盘红方朝画面上方，等棋盘叠加稳定后点「开始对局」。标准开局红方先走。暂停时先核对吸嘴和实物盘面，再点「继续对弈」。

公开包从新设备的标定开始。相机或棋盘位置、九点校准、舵机限位、收纳区和取放高度都要按实际设备复核。本地对弈可离线运行。可选的腾讯云复核由使用者通过环境变量 `TENCENT_TOKENHUB_API_KEY` 配置自己的密钥。

若 Windows 提示缺少 MSVC DLL，安装微软官方 Visual C++ x64 运行库。标准 USB HID 和 UVC 相机通常由 Windows 类驱动处理。使用 CH340/CH341 串口且系统缺少 COM 口时，参考设备厂商的驱动说明。

- [微软 Visual C++ 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist/)
- [Windows USB 类驱动](https://learn.microsoft.com/windows-hardware/drivers/usbcon/supported-usb-classes)

## 开发

`source/release` 含当前发布覆盖模块和构建入口。`source/integration`、`source/integration-history` 和 `source/training` 含配套源码。使用 Windows CPython 3.9 x64 运行 `py -3.9 source\release\build.py --output rebuilt.exe`，构建以包内 `main/Verity Robot.exe` 为模板。生成的 EXE 需要同目录下的运行依赖。训练使用独立 Python 环境及数据集，可将 `VERITY_ROBOT_TRAINING_ROOT` 指向训练目录。

本项目包含源自 Fe-Fool 的代码和 Pikafish 引擎。上游快照中的项目名称随本次发布调整，原作者归属及第三方许可证见 `LICENSE`、`source` 和随附模型声明。

- [Fe-Fool 上游](https://gitee.com/Kkoutianwu/Fe-Fool)
- [Pikafish 发布及对应源码](https://github.com/official-pikafish/Pikafish/releases/tag/Pikafish-2026-09-06)


## 下载 Windows 版

在 [GitHub Releases](https://github.com/chchaiai/verity-robot/releases) 下载运行包和合并脚本。

