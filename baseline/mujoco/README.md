# 双臂机器人 MuJoCo 手动控制台

Windows 队内运行包 v1.3，2026-12-01。

## 首次使用

1. 安装 64 位 Python 3.12，包含 Python Launcher（py）、pip 和 Tcl/Tk。
2. 将整个压缩包解压到可写目录。保留 XML、Python 文件和 meshes 文件夹的相对位置。
3. 双击 setup.cmd，联网安装依赖。出现 Setup complete 后按任意键关闭。
4. 双击 手动控制.cmd。后续启动直接执行这一步。

## 控制

底盘输入前进速度（m/s）和偏航角速度（°/s），两臂各输入六个目标角（°）。滑条即时应用单项，输入数字后按 Enter 提交。窗口上方显示碰撞，停车按钮使底盘减速并保持双臂。拖动画面可旋转观察，滚轮缩放。较高窗口同时展示左右臂。

## 模型与验证

scene.xml 是场景入口，robot.xml 定义机器人，meshes/ 提供 30 个连杆网格。manual.py 启动手动界面。安装后，在解压目录的命令提示符运行下列命令可播放自动演示或检查模型。

```cmd
.venv\Scripts\python.exe demo.py
.venv\Scripts\python.exe verify.py
```

这是离线仿真模型。驱动轮高度和接触参数按仿真承重调整，尚未做实物标定。
